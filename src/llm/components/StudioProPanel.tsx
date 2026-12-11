'use client';

import React, { useEffect, useMemo, useState } from 'react';
import clsx from 'clsx';
import { FontAwesomeIcon } from '@fortawesome/react-fontawesome';
import { faCalculator, faChevronRight, faCode, faLayerGroup, faMicrochip, faPlay, faVolumeHigh, faXmark } from '@fortawesome/free-solid-svg-icons';
import { useProgramState } from '../Sidebar';
import { BlKDepSpecial, IBlkDef } from '../GptModelLayout';
import { focusModelExample } from '../Program';
import { sharedVoiceNarrator } from './VoiceNarrator';
import { useTranslation } from 'react-i18next';
import { TFunction } from 'i18next';
import { getLangMeta } from '@/src/i18n/config';

interface IArchPreset {
    id: string;
    name: string;
    family: 'clásico' | 'moderno';
    paramsB: number;
    nLayers: number;
    hiddenC: number;
    nQHeads: number;
    nKvHeads: number;
    headDim: number;
    norm: string;
    posEnc: string;
    mlp: string;
    ctxMax: number;
    vocab: number;
    exampleIdx?: number;
}

const ARCH_PRESETS: IArchPreset[] = [
    { id: 'nano', name: 'nano-gpt (Demo)', family: 'clásico', paramsB: 0.000085, nLayers: 3, hiddenC: 48, nQHeads: 3, nKvHeads: 3, headDim: 16, norm: 'LayerNorm', posEnc: 'Learned Abs', mlp: 'GELU (2 mat)', ctxMax: 11, vocab: 3, exampleIdx: -1 },
    { id: 'gpt2s', name: 'GPT-2 Small', family: 'clásico', paramsB: 0.124, nLayers: 12, hiddenC: 768, nQHeads: 12, nKvHeads: 12, headDim: 64, norm: 'LayerNorm', posEnc: 'Learned Abs', mlp: 'GELU (2 mat)', ctxMax: 1024, vocab: 50257, exampleIdx: 0 },
    { id: 'qwen3_4b', name: 'Qwen3-4B (Tu localtools)', family: 'moderno', paramsB: 4.0, nLayers: 36, hiddenC: 2560, nQHeads: 32, nKvHeads: 8, headDim: 80, norm: 'RMSNorm', posEnc: 'RoPE 1M', mlp: 'SwiGLU (3 mat)', ctxMax: 65536, vocab: 151936, exampleIdx: 3 },
    { id: 'qwen_coder7', name: 'Qwen2.5-Coder-7B', family: 'moderno', paramsB: 7.6, nLayers: 28, hiddenC: 3584, nQHeads: 28, nKvHeads: 4, headDim: 128, norm: 'RMSNorm', posEnc: 'RoPE YARN', mlp: 'SwiGLU (3 mat)', ctxMax: 131072, vocab: 152064, exampleIdx: 4 },
    { id: 'llama3_8b', name: 'Llama-3.1-8B (GQA)', family: 'moderno', paramsB: 8.03, nLayers: 32, hiddenC: 4096, nQHeads: 32, nKvHeads: 8, headDim: 128, norm: 'RMSNorm', posEnc: 'RoPE 128k', mlp: 'SwiGLU (3 mat)', ctxMax: 131072, vocab: 128256, exampleIdx: 5 },
    { id: 'qwen_coder14', name: 'Qwen2.5-Coder-14B', family: 'moderno', paramsB: 14.7, nLayers: 48, hiddenC: 5120, nQHeads: 40, nKvHeads: 8, headDim: 128, norm: 'RMSNorm', posEnc: 'RoPE', mlp: 'SwiGLU (3 mat)', ctxMax: 131072, vocab: 152064, exampleIdx: 6 },
    { id: 'qwen_27b', name: 'Qwen3.8-27B (Tu localdeep)', family: 'moderno', paramsB: 27.0, nLayers: 64, hiddenC: 5120, nQHeads: 40, nKvHeads: 8, headDim: 128, norm: 'RMSNorm', posEnc: 'RoPE', mlp: 'SwiGLU (3 mat)', ctxMax: 65536, vocab: 151936, exampleIdx: 7 },
    { id: 'gpt3', name: 'GPT-3 (Referencia 175B)', family: 'clásico', paramsB: 175.0, nLayers: 96, hiddenC: 12288, nQHeads: 96, nKvHeads: 96, headDim: 128, norm: 'LayerNorm', posEnc: 'Learned Abs', mlp: 'GELU (2 mat)', ctxMax: 2048, vocab: 50257, exampleIdx: 2 },
];

type StudioTab = 'arch' | 'prompt' | 'vram' | 'math';

function pseudoTokenize(text: string): string[] {
    let raw = text.trim();
    if (!raw) return ['<bos>'];
    let parts = raw.match(/[A-Za-zÁÉÍÓÚáéíóúÑñ]+|\d+|[^\sA-Za-z0-9]/g) ?? [raw];
    return parts.slice(0, 12);
}

function computeDemoAttention(tokens: string[], headMode: number) {
    let n = tokens.length;
    let matrix: number[][] = [];
    for (let i = 0; i < n; i++) {
        let rowLogits: number[] = [];
        for (let j = 0; j < n; j++) {
            if (j > i) {
                rowLogits.push(-1e9);
                continue;
            }
            let score = 0;
            if (headMode === 0) {
                // Cabeza 0: atiende fuertemente al token inmediatamente anterior (sintaxis local)
                score = j === i - 1 ? 3.2 : j === i ? 1.4 : -0.15 * (i - j);
            } else if (headMode === 1) {
                // Cabeza 1: suma atención a tokens clave / inicio (attention sink) + coincidencia léxica
                let same = tokens[i].toLowerCase() === tokens[j].toLowerCase() ? 2.4 : 0;
                score = (j === 0 ? 1.9 : 0.2) + same - 0.08 * (i - j);
            } else {
                // Cabeza 2: similitud hash determinista Q·Kᵀ con decaimiento RoPE
                let h1 = Array.from(tokens[i].toLowerCase()).reduce((a, c) => a + c.charCodeAt(0) * 17, 1);
                let h2 = Array.from(tokens[j].toLowerCase()).reduce((a, c) => a + c.charCodeAt(0) * 17, 1);
                let sim = Math.cos((h1 - h2) * 0.13) * 1.8;
                score = sim - 0.1 * Math.abs(i - j);
            }
            rowLogits.push(score);
        }
        let maxL = Math.max(...rowLogits.filter(v => v > -1e8));
        let exps = rowLogits.map(v => (v < -1e8 ? 0 : Math.exp(v - maxL)));
        let sumE = exps.reduce((a, b) => a + b, 0) || 1;
        matrix.push(exps.map(e => e / sumE));
    }
    return matrix;
}

function describeSpecialOp(blk: IBlkDef, t: TFunction): { title: string; eq: string; desc: string } {
    let special = blk.deps?.special;
    if (special === BlKDepSpecial.Attention) {
        return {
            title: t('studio.ops.attnTitle'),
            eq: 'O[t, d] = Σ_s Softmax(Q·Kᵀ / √d_k)[t, s] · V[s, d]',
            desc: t('studio.ops.attnDesc'),
        };
    }
    if (special === BlKDepSpecial.Softmax || special === BlKDepSpecial.SoftmaxAggExp || special === BlKDepSpecial.SoftmaxAggMax) {
        return {
            title: t('studio.ops.softmaxTitle'),
            eq: 'p_i = exp(x_i - max(x)) / Σ_j exp(x_j - max(x))',
            desc: t('studio.ops.softmaxDesc'),
        };
    }
    if (special === BlKDepSpecial.LayerNorm || special === BlKDepSpecial.LayerNormMu || special === BlKDepSpecial.LayerNormSigma) {
        return {
            title: t('studio.ops.normTitle'),
            eq: 'LayerNorm: γ·(x - μ)/σ + β  |  RMSNorm (Qwen3): γ · x / √(mean(x²) + ε)',
            desc: t('studio.ops.normDesc'),
        };
    }
    if (special === BlKDepSpecial.Gelu) {
        return {
            title: t('studio.ops.geluTitle'),
            eq: 'GELU(x) ≈ 0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))  |  SwiGLU: SiLU(W_g x) ⊙ W_u x',
            desc: t('studio.ops.geluDesc'),
        };
    }
    if (special === BlKDepSpecial.InputEmbed) {
        return {
            title: t('studio.ops.embedTitle'),
            eq: 'X[t] = E_token[id_t] + E_pos[t]   (Qwen3/Llama: RoPE Q & K)',
            desc: t('studio.ops.embedDesc'),
        };
    }
    if (blk.deps?.dot) {
        return {
            title: t('studio.ops.dotTitle'),
            eq: 'Y[x, y] = Σ_i W[i, y] · X[x, i] + bias[y]',
            desc: t('studio.ops.dotDesc'),
        };
    }
    if (blk.deps?.add?.length) {
        return {
            title: t('studio.ops.addTitle'),
            eq: 'Residual_new = Residual_prev + Δ_sublayer',
            desc: t('studio.ops.addDesc'),
        };
    }
    return {
        title: blk.t === 'w' ? t('studio.ops.weightTitle') : t('studio.ops.actTitle'),
        eq: t(blk.t === 'w' ? 'studio.ops.weightEq' : 'studio.ops.actEq', { cx: blk.cx, cy: blk.cy, cz: blk.cz }),
        desc: blk.t === 'w' ? t('studio.ops.weightDesc') : t('studio.ops.actDesc'),
    };
}

export const StudioProPanel: React.FC = () => {
    const { t, i18n } = useTranslation();
    const progState = useProgramState();
    const [open, setOpen] = useState(false);
    const [tab, setTab] = useState<StudioTab>('arch');

    // Tab 1: Modern Arch comparison
    const [selectedArchId, setSelectedArchId] = useState('qwen3_4b');
    const selectedArch = useMemo(
        () => ARCH_PRESETS.find(a => a.id === selectedArchId) ?? ARCH_PRESETS[2],
        [selectedArchId]
    );

    // Tab 2: Live Prompt + Attention + :3083 proxy
    const [promptText, setPromptText] = useState('Sort: C B A');
    const [headMode, setHeadMode] = useState(0);
    const [hoverAttnCell, setHoverAttnCell] = useState<{ i: number; j: number; w: number } | null>(null);
    const [localBaseUrl, setLocalBaseUrl] = useState('http://127.0.0.1:3083/v1');
    const [localOnline, setLocalOnline] = useState(false);
    const [localModels, setLocalModels] = useState<{ id: string; status: string }[]>([]);
    const [localModelId, setLocalModelId] = useState('Qwen3-4B-Q4_K_M');
    const [noThink, setNoThink] = useState(true);
    const [temp, setTemp] = useState(0.2);
    const [inferLoading, setInferLoading] = useState(false);
    const [inferResult, setInferResult] = useState<any>(null);

    // Tab 3: VRAM & KV-Cache Calculator
    const [vramModelId, setVramModelId] = useState('qwen_coder14');
    const [weightBits, setWeightBits] = useState<number>(4.8); // Q4_K_M
    const [kvBits, setKvBits] = useState<number>(8.5); // q8_0
    const [ctxLen, setCtxLen] = useState<number>(65536);
    const [slotsNp, setSlotsNp] = useState<number>(1);
    const [forceMhaCompare, setForceMhaCompare] = useState(false);

    const demoTokens = useMemo(() => pseudoTokenize(promptText), [promptText]);
    const attnMatrix = useMemo(() => computeDemoAttention(demoTokens, headMode), [demoTokens, headMode]);

    useEffect(() => {
        if (!open || tab !== 'prompt') return;
        let cancelled = false;
        const cleanBase = localBaseUrl.replace(/\/+$/, '');
        fetch(`${cleanBase}/models`, { signal: AbortSignal.timeout(2000) })
            .then(r => r.json())
            .then(d => {
                if (cancelled) return;
                const models = Array.isArray(d?.data) ? d.data : [];
                setLocalOnline(true);
                if (models.length) {
                    const formatted = models.map((m: any) => ({
                        id: String(m.id),
                        status: String(m?.status?.value ?? m?.status ?? 'loaded'),
                    }));
                    setLocalModels(formatted);
                    setLocalModelId(prev => (formatted.some((m: any) => m.id === prev) ? prev : formatted[0].id));
                }
            })
            .catch(() => {
                if (!cancelled) setLocalOnline(false);
            });
        return () => {
            cancelled = true;
        };
    }, [open, tab, localBaseUrl]);

    async function runLocalInference() {
        setInferLoading(true);
        setInferResult(null);
        const cleanBase = localBaseUrl.replace(/\/+$/, '');
        const t0 = performance.now();
        try {
            const payload: Record<string, unknown> = {
                model: localModelId,
                messages: [
                    {
                        role: 'system',
                        content: t('studio.systemPromptInfer'),
                    },
                    { role: 'user', content: promptText },
                ],
                temperature: temp,
                max_tokens: 160,
                logprobs: true,
                top_logprobs: 5,
            };
            if (noThink) {
                payload.chat_template_kwargs = { enable_thinking: false };
            }
            const res = await fetch(`${cleanBase}/chat/completions`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
                signal: AbortSignal.timeout(45000),
            });
            const latencyMs = Math.round(performance.now() - t0);
            if (!res.ok) {
                const errText = await res.text();
                setInferResult({ error: `HTTP ${res.status}: ${errText.slice(0, 260)}`, latencyMs });
                return;
            }
            const data = await res.json();
            const choice = data?.choices?.[0];
            setInferResult({
                ok: true,
                model: data?.model ?? localModelId,
                text: choice?.message?.content ?? '',
                usage: data?.usage ?? null,
                timings: data?.timings ?? null,
                logprobs: Array.isArray(choice?.logprobs?.content) ? choice.logprobs.content.slice(0, 24) : [],
                latencyMs,
            });
        } catch (err: any) {
            setInferResult({ error: err?.message ?? t('studio.connectError') });
        } finally {
            setInferLoading(false);
        }
    }

    function focusExampleIn3D(exampleIdx: number | undefined) {
        if (exampleIdx === undefined) return;
        focusModelExample(progState, exampleIdx);
    }

    const vramSpec = useMemo(() => {
        const m = ARCH_PRESETS.find(a => a.id === vramModelId) ?? ARCH_PRESETS[5];
        const kvHeads = forceMhaCompare ? m.nQHeads : m.nKvHeads;
        const weightsGb = (m.paramsB * 1e9 * (weightBits / 8)) / 1024 ** 3;
        const kvBytesPerTok = 2 * m.nLayers * kvHeads * m.headDim * (kvBits / 8);
        const kvGb = (kvBytesPerTok * ctxLen * slotsNp) / 1024 ** 3;
        const runtimeGb = 0.65;
        const totalGb = weightsGb + kvGb + runtimeGb;

        // Comparación con MHA clásico (sin GQA) y sin q8_0 KV
        const kvMhaFp16Gb = ((2 * m.nLayers * m.nQHeads * m.headDim * 2) * ctxLen * slotsNp) / 1024 ** 3;
        const gqaFactor = m.nQHeads / Math.max(1, m.nKvHeads);
        return { m, kvHeads, weightsGb, kvGb, runtimeGb, totalGb, kvMhaFp16Gb, gqaFactor };
    }, [vramModelId, weightBits, kvBits, ctxLen, slotsNp, forceMhaCompare]);

    const hoverTarget = progState.display?.hoverTarget;
    const hoverBlk = hoverTarget?.mainCube;
    const hoverOp = hoverBlk ? describeSpecialOp(hoverBlk, t) : null;

    const samplePrompts = t('studio.samplePrompts', { returnObjects: true }) as string[];
    const langMeta = getLangMeta(i18n.language);

    if (!open) {
        return (
            <button
                onClick={() => setOpen(true)}
                className="absolute bottom-3 right-3 z-20 flex items-center gap-2 px-3.5 py-2 rounded-lg bg-slate-900 text-amber-300 border border-amber-500/50 shadow-lg hover:bg-slate-800 cursor-pointer text-xs font-bold tracking-wide"
                title={t('studio.openBtnTooltip')}
            >
                <FontAwesomeIcon icon={faMicrochip} />
                <span>{t('studio.openBtnLabel')}</span>
            </button>
        );
    }

    return (
        <div className="absolute top-2 right-2 bottom-2 z-30 w-[min(560px,95vw)] bg-slate-950/95 text-slate-100 border border-slate-700 rounded-xl shadow-2xl flex flex-col overflow-hidden backdrop-blur">
            <div className="flex items-center justify-between px-4 py-2.5 bg-slate-900 border-b border-slate-800">
                <div className="flex items-center gap-2">
                    <FontAwesomeIcon icon={faMicrochip} className="text-amber-400" />
                    <span className="font-bold text-sm">{t('studio.panelTitle')}</span>
                </div>
                <button
                    onClick={() => setOpen(false)}
                    className="p-1.5 rounded hover:bg-slate-800 text-slate-300 cursor-pointer"
                    title={t('studio.closePanel')}
                >
                    <FontAwesomeIcon icon={faXmark} />
                </button>
            </div>

            <div className="grid grid-cols-4 gap-1 p-1.5 bg-slate-900/80 border-b border-slate-800 text-xs">
                {[
                    { id: 'arch', label: t('studio.tabArch'), icon: faLayerGroup },
                    { id: 'prompt', label: t('studio.tabPrompt'), icon: faPlay },
                    { id: 'vram', label: t('studio.tabVram'), icon: faCalculator },
                    { id: 'math', label: t('studio.tabMath'), icon: faCode },
                ].map(tabItem => (
                    <button
                        key={tabItem.id}
                        onClick={() => setTab(tabItem.id as StudioTab)}
                        className={clsx(
                            'py-1.5 px-2 rounded-md font-semibold flex items-center justify-center gap-1.5 cursor-pointer transition-colors',
                            tab === tabItem.id ? 'bg-amber-500 text-slate-950' : 'text-slate-300 hover:bg-slate-800'
                        )}
                    >
                        <FontAwesomeIcon icon={tabItem.icon} />
                        <span>{tabItem.label}</span>
                    </button>
                ))}
            </div>

            <div className="flex-1 overflow-y-auto p-4 space-y-4 text-xs leading-relaxed">
                {/* ==================== TAB 1: MODERN ARCH ==================== */}
                {tab === 'arch' && (
                    <>
                        <div className="flex flex-wrap gap-1.5">
                            {ARCH_PRESETS.map(p => (
                                <button
                                    key={p.id}
                                    onClick={() => setSelectedArchId(p.id)}
                                    className={clsx(
                                        'px-2.5 py-1 rounded border text-xs cursor-pointer',
                                        selectedArchId === p.id
                                            ? 'bg-emerald-500/20 border-emerald-400 text-emerald-200 font-bold'
                                            : 'bg-slate-900 border-slate-700 text-slate-300 hover:bg-slate-800'
                                    )}
                                >
                                    {t(`studio.presetNames.${p.id}`, { defaultValue: p.name })}
                                </button>
                            ))}
                        </div>

                        <div className="p-3 rounded-lg bg-slate-900 border border-slate-800 space-y-2">
                            <div className="flex items-center justify-between">
                                <div>
                                    <div className="text-sm font-bold text-amber-300">{t(`studio.presetNames.${selectedArch.id}`, { defaultValue: selectedArch.name })}</div>
                                    <div className="text-slate-400">
                                        {t('studio.blocksMeta', {
                                            layers: selectedArch.nLayers,
                                            hidden: selectedArch.hiddenC,
                                            qHeads: selectedArch.nQHeads,
                                            kvHeads: selectedArch.nKvHeads,
                                            headDim: selectedArch.headDim,
                                        })}
                                    </div>
                                </div>
                                {selectedArch.exampleIdx !== undefined && (
                                    <button
                                        onClick={() => focusExampleIn3D(selectedArch.exampleIdx)}
                                        className="px-2.5 py-1 rounded bg-blue-600 hover:bg-blue-500 text-white font-semibold flex items-center gap-1 cursor-pointer"
                                    >
                                        <span>{t('studio.viewIn3D')}</span>
                                        <FontAwesomeIcon icon={faChevronRight} />
                                    </button>
                                )}
                            </div>
                            <div className="grid grid-cols-3 gap-2 pt-1">
                                <div className="p-2 rounded bg-slate-950 border border-slate-800">
                                    <div className="text-slate-400">{t('studio.normLabel')}</div>
                                    <div className="font-bold text-emerald-300">{selectedArch.norm}</div>
                                </div>
                                <div className="p-2 rounded bg-slate-950 border border-slate-800">
                                    <div className="text-slate-400">{t('studio.posLabel')}</div>
                                    <div className="font-bold text-sky-300">{selectedArch.posEnc}</div>
                                </div>
                                <div className="p-2 rounded bg-slate-950 border border-slate-800">
                                    <div className="text-slate-400">{t('studio.mlpLabel')}</div>
                                    <div className="font-bold text-purple-300">{selectedArch.mlp}</div>
                                </div>
                            </div>
                        </div>

                        <div className="p-3 rounded-lg bg-slate-900 border border-slate-800 space-y-2">
                            <div className="font-bold text-slate-200">
                                {t('studio.diffHeading')}
                            </div>
                            <table className="w-full text-left border-collapse text-[11px]">
                                <thead>
                                    <tr className="border-b border-slate-700 text-slate-400">
                                        <th className="py-1">{t('studio.colComponent')}</th>
                                        <th className="py-1">{t('studio.colClassic')}</th>
                                        <th className="py-1 text-emerald-300">{t('studio.colModern')}</th>
                                    </tr>
                                </thead>
                                <tbody className="divide-y divide-slate-800">
                                    <tr>
                                        <td className="py-1.5 font-semibold">{t('studio.rowAttnLabel')}</td>
                                        <td>{t('studio.rowAttnClassic')}</td>
                                        <td className="text-emerald-200"><b>GQA</b> ({t('studio.rowAttnModern', { qHeads: selectedArch.nQHeads, kvHeads: selectedArch.nKvHeads, ratio: (selectedArch.nQHeads / selectedArch.nKvHeads).toFixed(0) })})</td>
                                    </tr>
                                    <tr>
                                        <td className="py-1.5 font-semibold">{t('studio.rowPosLabel')}</td>
                                        <td>{t('studio.rowPosClassic')}</td>
                                        <td className="text-sky-200"><b>RoPE</b>: {t('studio.rowPosModern')}</td>
                                    </tr>
                                    <tr>
                                        <td className="py-1.5 font-semibold">{t('studio.rowNormLabel')}</td>
                                        <td>{t('studio.rowNormClassic')}</td>
                                        <td className="text-amber-200"><b>RMSNorm</b> {t('studio.rowNormModern')}</td>
                                    </tr>
                                    <tr>
                                        <td className="py-1.5 font-semibold">{t('studio.rowMlpLabel')}</td>
                                        <td>{t('studio.rowMlpClassic')}</td>
                                        <td className="text-purple-200"><b>SwiGLU</b>: {t('studio.rowMlpModern')}</td>
                                    </tr>
                                </tbody>
                            </table>

                            {/* Compact GQA SVG diagram */}
                            <svg viewBox="0 0 420 96" className="w-full h-24 bg-slate-950 rounded border border-slate-800 p-1">
                                <text x="10" y="16" fill="#94a3b8" fontSize="10" fontWeight="bold">{t('studio.gqaDiagramTitle', { qHeads: selectedArch.nQHeads, kvHeads: selectedArch.nKvHeads })}</text>
                                {[0, 1, 2, 3, 4, 5, 6, 7].map(i => (
                                    <g key={i}>
                                        <rect x={14 + i * 48} y="26" width="38" height="20" rx="4" fill="#1e3a8a" stroke="#60a5fa" />
                                        <text x={33 + i * 48} y="40" textAnchor="middle" fill="#e0f2fe" fontSize="9">Q{i}</text>
                                        <line x1={33 + i * 48} y1="46" x2={57 + Math.floor(i / 4) * 192} y2="66" stroke="#f59e0b" strokeWidth="1.2" strokeOpacity="0.7" />
                                    </g>
                                ))}
                                {[0, 1].map(g => (
                                    <g key={g}>
                                        <rect x={28 + g * 192} y="66" width="144" height="22" rx="5" fill="#065f46" stroke="#34d399" />
                                        <text x={100 + g * 192} y="80" textAnchor="middle" fill="#d1fae5" fontSize="9.5" fontWeight="bold">{t('studio.kvGroupLabel', { g })}</text>
                                    </g>
                                ))}
                            </svg>
                        </div>
                    </>
                )}

                {/* ==================== TAB 2: LIVE PROMPT & :3083 ==================== */}
                {tab === 'prompt' && (
                    <>
                        <div className="space-y-2 p-3 rounded-lg bg-slate-900 border border-slate-800">
                            <div className="flex items-center justify-between">
                                <span className="font-bold text-slate-200">{t('studio.promptHeading')}</span>
                                <span className={clsx('px-2 py-0.5 rounded-full text-[10px] font-bold', localOnline ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40' : 'bg-slate-800 text-slate-400')}>
                                    {localOnline ? t('studio.serverOnline') : t('studio.serverOffline')}
                                </span>
                            </div>
                            <textarea
                                className="w-full p-2 rounded bg-slate-950 border border-slate-700 text-slate-100 text-xs font-mono"
                                rows={2}
                                value={promptText}
                                onChange={e => setPromptText(e.target.value)}
                                placeholder={t('studio.promptPlaceholder')}
                            />
                            <div className="flex flex-wrap gap-1.5">
                                {samplePrompts.map(sample => (
                                    <button
                                        key={sample}
                                        onClick={() => setPromptText(sample)}
                                        className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer text-[11px]"
                                    >
                                        {sample}
                                    </button>
                                ))}
                            </div>
                            <div className="pt-1">
                                <div className="text-[11px] text-slate-400 mb-1">{t('studio.tokensCount', { count: demoTokens.length })}</div>
                                <div className="flex flex-wrap gap-1">
                                    {demoTokens.map((tok, i) => (
                                        <span key={i} className="px-1.5 py-0.5 rounded bg-indigo-950 border border-indigo-700 text-indigo-200 font-mono text-[11px]">
                                            <span className="text-indigo-400 mr-1">t{i}:</span>{tok}
                                        </span>
                                    ))}
                                </div>
                            </div>
                        </div>

                        {/* Heatmap Matriz Causal Q·Kᵀ */}
                        <div className="p-3 rounded-lg bg-slate-900 border border-slate-800 space-y-2">
                            <div className="flex items-center justify-between flex-wrap gap-2">
                                <span className="font-bold text-amber-300">{t('studio.heatmapTitle')}</span>
                                <select
                                    className="px-2 py-1 rounded bg-slate-950 border border-slate-700 text-[11px]"
                                    value={headMode}
                                    onChange={e => setHeadMode(Number(e.target.value))}
                                >
                                    <option value={0}>{t('studio.head0')}</option>
                                    <option value={1}>{t('studio.head1')}</option>
                                    <option value={2}>{t('studio.head2')}</option>
                                </select>
                            </div>
                            <div className="overflow-x-auto">
                                <table className="border-collapse text-[10px] font-mono">
                                    <thead>
                                        <tr>
                                            <th className="p-1 text-slate-500">Q \ K</th>
                                            {demoTokens.map((tok, j) => (
                                                <th key={j} className="p-1 text-slate-400 max-w-[44px] truncate">{tok}</th>
                                            ))}
                                        </tr>
                                    </thead>
                                    <tbody>
                                        {attnMatrix.map((row, i) => (
                                            <tr key={i}>
                                                <td className="p-1 text-slate-300 font-semibold max-w-[54px] truncate">{demoTokens[i]}</td>
                                                {row.map((val, j) => {
                                                    const masked = j > i;
                                                    return (
                                                        <td
                                                            key={j}
                                                            onMouseEnter={() => setHoverAttnCell({ i, j, w: val })}
                                                            style={{
                                                                backgroundColor: masked
                                                                    ? 'rgba(15,23,42,0.4)'
                                                                    : `rgba(16, 185, 129, ${Math.max(0.08, val)})`,
                                                            }}
                                                            className="w-8 h-6 text-center border border-slate-800 cursor-crosshair text-white"
                                                        >
                                                            {masked ? '×' : `${Math.round(val * 100)}`}
                                                        </td>
                                                    );
                                                })}
                                            </tr>
                                        ))}
                                    </tbody>
                                </table>
                            </div>
                            {hoverAttnCell && (
                                <div className="text-[11px] text-emerald-300">
                                    {t('studio.hoverDetailPre')} <b>&quot;{demoTokens[hoverAttnCell.i]}&quot;</b> {t('studio.hoverDetailMid')}{' '}
                                    <b>{(hoverAttnCell.w * 100).toFixed(1)}%</b> {t('studio.hoverDetailPost')}{' '}
                                    <b>&quot;{demoTokens[hoverAttnCell.j]}&quot;</b>{' '}
                                    {hoverAttnCell.j > hoverAttnCell.i ? t('studio.causalMasked') : ''}
                                </div>
                            )}
                        </div>

                        {/* Real Inference :3083 */}
                        <div className="p-3 rounded-lg bg-slate-900 border border-slate-800 space-y-2">
                            <input
                                type="text"
                                value={localBaseUrl}
                                onChange={e => setLocalBaseUrl(e.target.value)}
                                className="w-full px-2 py-1 rounded bg-slate-950 border border-slate-800 text-[11px] font-mono text-slate-300"
                                title={t('studio.endpointTitle')}
                            />
                            <div className="flex items-center gap-2 flex-wrap">
                                <select
                                    className="px-2 py-1 rounded bg-slate-950 border border-slate-700 text-xs flex-1"
                                    value={localModelId}
                                    onChange={e => setLocalModelId(e.target.value)}
                                >
                                    {localModels.length
                                        ? localModels.map(m => (
                                              <option key={m.id} value={m.id}>
                                                  {m.id} ({m.status})
                                              </option>
                                          ))
                                        : [
                                              <option key="q4" value="Qwen3-4B-Q4_K_M">Qwen3-4B-Q4_K_M</option>,
                                              <option key="c7" value="Qwen2.5-Coder-7B-Instruct-abliterated-Q4_K_M">Qwen2.5-Coder-7B</option>,
                                          ]}
                                </select>
                                <label className="flex items-center gap-1 text-[11px]">
                                    <input type="checkbox" checked={noThink} onChange={e => setNoThink(e.target.checked)} />
                                    <span>--no-think</span>
                                </label>
                                <span className="text-[11px] text-slate-400">T={temp}</span>
                                <input type="range" min={0} max={1} step={0.1} value={temp} onChange={e => setTemp(parseFloat(e.target.value))} className="w-16" />
                            </div>
                            <button
                                onClick={runLocalInference}
                                disabled={inferLoading}
                                className="w-full py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white font-bold cursor-pointer"
                            >
                                {inferLoading ? t('studio.runLoading') : t('studio.runButton')}
                            </button>

                            {inferResult && (
                                <div className="p-2.5 rounded bg-slate-950 border border-slate-700 space-y-2">
                                    {inferResult.error ? (
                                        <div className="text-red-300">{inferResult.error}</div>
                                    ) : (
                                        <>
                                            <div className="flex items-center justify-between text-[11px] text-slate-400">
                                                <span>
                                                    {inferResult.model} · {inferResult.latencyMs} ms
                                                    {inferResult.usage ? ` · in=${inferResult.usage.prompt_tokens} out=${inferResult.usage.completion_tokens}` : ''}
                                                    {inferResult.timings?.predicted_per_second ? ` · ${inferResult.timings.predicted_per_second.toFixed(1)} tok/s` : ''}
                                                </span>
                                                <button
                                                    onClick={() => sharedVoiceNarrator.speak(inferResult.text, { lang: i18n.language })}
                                                    className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-amber-300 cursor-pointer flex items-center gap-1"
                                                >
                                                    <FontAwesomeIcon icon={faVolumeHigh} />
                                                    <span>{t('studio.readOutput')}</span>
                                                </button>
                                            </div>
                                            <div className="text-slate-100 whitespace-pre-wrap">{inferResult.text}</div>
                                            {Array.isArray(inferResult.logprobs) && inferResult.logprobs.length > 0 && (
                                                <div className="pt-1 border-t border-slate-800">
                                                    <div className="text-[10px] text-slate-400 mb-1">{t('studio.logprobsTitle')}</div>
                                                    <div className="flex flex-wrap gap-1">
                                                        {inferResult.logprobs.slice(0, 14).map((lp: any, idx: number) => (
                                                            <span key={idx} className="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-700 font-mono text-[10px]">
                                                                {lp.token} <b className="text-emerald-300">{(Math.exp(lp.logprob) * 100).toFixed(0)}%</b>
                                                            </span>
                                                        ))}
                                                    </div>
                                                </div>
                                            )}
                                        </>
                                    )}
                                </div>
                            )}
                        </div>
                    </>
                )}

                {/* ==================== TAB 3: VRAM & KV-CACHE ==================== */}
                {tab === 'vram' && (
                    <div className="space-y-3">
                        <div className="p-3 rounded-lg bg-slate-900 border border-slate-800 space-y-2.5">
                            <div>
                                <label className="block text-slate-400 mb-1">{t('studio.vramModelLabel')}</label>
                                <select
                                    className="w-full px-2 py-1.5 rounded bg-slate-950 border border-slate-700 text-xs"
                                    value={vramModelId}
                                    onChange={e => setVramModelId(e.target.value)}
                                >
                                    {ARCH_PRESETS.filter(a => a.paramsB >= 0.1).map(p => (
                                        <option key={p.id} value={p.id}>
                                            {t(`studio.presetNames.${p.id}`, { defaultValue: p.name })} ({p.paramsB}B params)
                                        </option>
                                    ))}
                                </select>
                            </div>
                            <div className="grid grid-cols-2 gap-2">
                                <div>
                                    <label className="block text-slate-400 mb-1">{t('studio.vramWeightQuant')}</label>
                                    <select className="w-full px-2 py-1.5 rounded bg-slate-950 border border-slate-700" value={weightBits} onChange={e => setWeightBits(Number(e.target.value))}>
                                        <option value={16}>FP16 (16 bits)</option>
                                        <option value={8.5}>Q8_0 (~8.5 bits)</option>
                                        <option value={4.8}>Q4_K_M (~4.8 bits)</option>
                                    </select>
                                </div>
                                <div>
                                    <label className="block text-slate-400 mb-1">{t('studio.vramKvQuant')}</label>
                                    <select className="w-full px-2 py-1.5 rounded bg-slate-950 border border-slate-700" value={kvBits} onChange={e => setKvBits(Number(e.target.value))}>
                                        <option value={16}>FP16 (16 bits)</option>
                                        <option value={8.5}>Q8_0 (-ctk/-ctv q8_0)</option>
                                        <option value={4.5}>Q4_0 (~4.5 bits)</option>
                                    </select>
                                </div>
                            </div>
                            <div>
                                <label className="flex justify-between text-slate-300 mb-1">
                                    <span>{t('studio.vramCtxWindow')}</span>
                                    <b>{ctxLen.toLocaleString(langMeta.dateLocale)} {t('studio.vramTokensSuffix')}</b>
                                </label>
                                <input type="range" min={2048} max={65536} step={2048} value={ctxLen} onChange={e => setCtxLen(Number(e.target.value))} className="w-full" />
                            </div>
                            <div className="flex items-center justify-between gap-2">
                                <label className="flex items-center gap-1.5 cursor-pointer">
                                    <input type="checkbox" checked={forceMhaCompare} onChange={e => setForceMhaCompare(e.target.checked)} />
                                    <span>{t('studio.vramForceMha')}</span>
                                </label>
                                <div className="flex items-center gap-1.5">
                                    <span className="text-slate-400">Slots (-np):</span>
                                    {[1, 2, 4].map(n => (
                                        <button
                                            key={n}
                                            onClick={() => setSlotsNp(n)}
                                            className={clsx('px-2 py-0.5 rounded border cursor-pointer', slotsNp === n ? 'bg-amber-500 text-slate-950 font-bold border-amber-400' : 'bg-slate-950 border-slate-700')}
                                        >
                                            {n}
                                        </button>
                                    ))}
                                </div>
                            </div>
                        </div>

                        <div className="p-3 rounded-lg bg-slate-900 border border-slate-800 space-y-2.5">
                            <div className="flex items-baseline justify-between">
                                <span className="font-bold text-slate-200">{t('studio.vramTotalHeading')}</span>
                                <span className={clsx('text-lg font-extrabold', vramSpec.totalGb <= 18 ? 'text-emerald-400' : vramSpec.totalGb <= 22.5 ? 'text-amber-300' : 'text-red-400')}>
                                    {vramSpec.totalGb.toFixed(2)} GB
                                </span>
                            </div>

                            <div className="w-full h-5 rounded-full bg-slate-950 border border-slate-700 overflow-hidden flex">
                                <div style={{ width: `${Math.min(100, (vramSpec.weightsGb / 24) * 100)}%` }} className="bg-sky-500 h-full" title={t('studio.vramWeightsTitle')} />
                                <div style={{ width: `${Math.min(100, (vramSpec.kvGb / 24) * 100)}%` }} className="bg-amber-400 h-full" title={t('studio.vramKvTitle')} />
                                <div style={{ width: `${Math.min(100, (vramSpec.runtimeGb / 24) * 100)}%` }} className="bg-slate-500 h-full" title={t('studio.vramRuntimeTitle')} />
                            </div>

                            <div className="grid grid-cols-3 gap-2 text-[11px]">
                                <div className="p-2 rounded bg-slate-950 border border-slate-800">
                                    <div className="text-sky-300 font-bold">{t('studio.vramWeightsShort')}</div>
                                    <div>{vramSpec.weightsGb.toFixed(2)} GB</div>
                                </div>
                                <div className="p-2 rounded bg-slate-950 border border-slate-800">
                                    <div className="text-amber-300 font-bold">KV-Cache</div>
                                    <div>{vramSpec.kvGb.toFixed(2)} GB</div>
                                </div>
                                <div className="p-2 rounded bg-slate-950 border border-slate-800">
                                    <div className="text-slate-400 font-bold">{t('studio.vramFreeShort')}</div>
                                    <div>{Math.max(0, 24 - vramSpec.totalGb).toFixed(2)} GB</div>
                                </div>
                            </div>

                            <div className="text-[11px] text-slate-300 bg-slate-950 p-2 rounded border border-slate-800">
                                {t('studio.vramSavings', {
                                    mhaGb: vramSpec.kvMhaFp16Gb.toFixed(2),
                                    gqaFactor: vramSpec.gqaFactor.toFixed(0),
                                    kvGb: vramSpec.kvGb.toFixed(2),
                                })}
                            </div>
                        </div>
                    </div>
                )}

                {/* ==================== TAB 4: LIVE 3D MATH INSPECTOR ==================== */}
                {tab === 'math' && (
                    <div className="space-y-3">
                        {hoverBlk && hoverTarget ? (
                            <div className="p-3 rounded-lg bg-slate-900 border border-emerald-500/60 space-y-2">
                                <div className="flex items-center justify-between">
                                    <span className="font-bold text-emerald-300 text-sm">{hoverBlk.name || t('studio.mathActiveFallback')}</span>
                                    <span className="px-2 py-0.5 rounded bg-slate-950 border border-slate-700 font-mono text-[11px]">
                                        ({hoverBlk.cx} × {hoverBlk.cy} × {hoverBlk.cz})
                                    </span>
                                </div>
                                <div className="text-amber-200 font-semibold">{hoverOp?.title}</div>
                                <div className="p-2 rounded bg-slate-950 border border-slate-800 font-mono text-[11px] text-sky-300">
                                    {hoverOp?.eq}
                                </div>
                                <p className="text-slate-300">{hoverOp?.desc}</p>
                                <div className="text-[11px] text-slate-400">
                                    {t('studio.mathCellLabel')} <code>x={hoverTarget.mainIdx.x}, y={hoverTarget.mainIdx.y}, batch={hoverTarget.mainIdx.z}</code>
                                </div>
                                {hoverBlk.deps?.dot && (
                                    <div className="text-[11px] text-slate-300 pt-1 border-t border-slate-800">
                                        <b>{t('studio.mathDotInputs')}</b> <code>{hoverBlk.deps.dot[0].src.name}</code> × <code>{hoverBlk.deps.dot[1].src.name}</code>
                                    </div>
                                )}
                            </div>
                        ) : (
                            <div className="p-3 rounded-lg bg-slate-900 border border-slate-800 text-slate-300">
                                {t('studio.mathEmptyHint')}
                            </div>
                        )}

                        <div className="p-3 rounded-lg bg-slate-900 border border-slate-800 space-y-2">
                            <div className="font-bold text-slate-200">{t('studio.mathLayerRefTitle', { blocks: progState.layout?.shape.nBlocks ?? 3 })}</div>
                            <div className="space-y-1.5 max-h-72 overflow-y-auto pr-1">
                                {(progState.layout?.cubes ?? [])
                                    .filter(c => !!c.name)
                                    .slice(0, 18)
                                    .map((blk, idx) => {
                                        const info = describeSpecialOp(blk, t);
                                        return (
                                            <div key={idx} className="p-2 rounded bg-slate-950 border border-slate-800 flex flex-col gap-0.5">
                                                <div className="flex justify-between items-center">
                                                    <span className="font-semibold text-sky-300">{blk.name}</span>
                                                    <span className="font-mono text-[10px] text-slate-400">
                                                        {blk.t === 'w' ? t('studio.typeWeight') : blk.t === 'a' ? t('studio.typeAggregate') : t('studio.typeActivation')} · ({blk.cx}×{blk.cy}×{blk.cz})
                                                    </span>
                                                </div>
                                                <div className="text-[11px] text-slate-400">{info.eq}</div>
                                            </div>
                                        );
                                    })}
                            </div>
                        </div>
                    </div>
                )}
            </div>
        </div>
    );
};
