/**
 * Multi-language Web Speech API narrator synced with the 3D walkthrough.
 * 100% browser-local (uses native OS/browser voices with zero external API keys).
 */

import i18next, { getLangMeta, normalizeLangCode } from '@/src/i18n/config';

export interface IVoiceOption {
    name: string;
    lang: string;
    voiceURI: string;
    isPreferred: boolean;
}

export function cleanTextForSpeech(raw: string, langCode?: string): string {
    if (!raw) return '';
    const lang = normalizeLangCode(langCode ?? i18next.language);
    const isEs = lang === 'es';
    return raw
        .replace(/[`*_#]/g, ' ')
        .replace(/Q·Kᵀ/g, isEs ? 'Q por K transpuesta' : 'Q times K transpose')
        .replace(/Q\s*×\s*K\^?T/gi, isEs ? 'Q por K transpuesta' : 'Q times K transpose')
        .replace(/\bW_Q\b/g, isEs ? 'matriz W Q' : 'W Q matrix')
        .replace(/\bW_K\b/g, isEs ? 'matriz W K' : 'W K matrix')
        .replace(/\bW_V\b/g, isEs ? 'matriz W V' : 'W V matrix')
        .replace(/\bGQA\b/g, 'G Q A')
        .replace(/\bMHA\b/g, 'M H A')
        .replace(/\bMLP\b/g, 'M L P')
        .replace(/\bRMSNorm\b/g, 'R M S Norm')
        .replace(/\bLayerNorm\b/g, 'Layer Norm')
        .replace(/\bSwiGLU\b/g, 'Swi G L U')
        .replace(/\bRoPE\b/g, 'RoPE')
        .replace(/\bKV[- ]?Cache\b/gi, isEs ? 'caché K V' : 'K V Cache')
        .replace(/\bGPT-3\b/g, 'G P T 3')
        .replace(/\bGPT-2\b/g, 'G P T 2')
        .replace(/\bnano-gpt\b/gi, 'nano G P T')
        .replace(/\s+/g, ' ')
        .trim();
}

export class VoiceNarrator {
    private generation = 0;
    private speaking = false;
    private listeners = new Set<() => void>();

    isSupported(): boolean {
        return typeof window !== 'undefined' && 'speechSynthesis' in window && typeof SpeechSynthesisUtterance !== 'undefined';
    }

    isSpeaking(): boolean {
        return this.speaking;
    }

    subscribe(fn: () => void): () => void {
        this.listeners.add(fn);
        return () => this.listeners.delete(fn);
    }

    private notify() {
        for (let fn of this.listeners) {
            fn();
        }
    }

    getAvailableVoices(langCode?: string): SpeechSynthesisVoice[] {
        if (!this.isSupported()) return [];
        const lang = normalizeLangCode(langCode ?? i18next.language);
        let voices = window.speechSynthesis.getVoices() || [];
        return [...voices].sort((a, b) => {
            let aMatch = a.lang.toLowerCase().startsWith(lang) ? 0 : 1;
            let bMatch = b.lang.toLowerCase().startsWith(lang) ? 0 : 1;
            if (aMatch !== bMatch) return aMatch - bMatch;
            if (lang === 'es') {
                let aMx = a.lang.toLowerCase().includes('mx') || a.lang.toLowerCase().includes('419') ? 0 : 1;
                let bMx = b.lang.toLowerCase().includes('mx') || b.lang.toLowerCase().includes('419') ? 0 : 1;
                if (aMx !== bMx) return aMx - bMx;
            } else {
                let aUs = a.lang.toLowerCase().includes('us') ? 0 : 1;
                let bUs = b.lang.toLowerCase().includes('us') ? 0 : 1;
                if (aUs !== bUs) return aUs - bUs;
            }
            return a.name.localeCompare(b.name);
        });
    }

    pickBestVoiceForLang(langCode?: string, preferredUri?: string): SpeechSynthesisVoice | null {
        const lang = normalizeLangCode(langCode ?? i18next.language);
        let voices = this.getAvailableVoices(lang);
        if (!voices.length) return null;
        if (preferredUri) {
            let found = voices.find(v => v.voiceURI === preferredUri);
            if (found) return found;
        }
        if (lang === 'es') {
            return (
                voices.find(v => v.lang.toLowerCase().startsWith('es-mx')) ||
                voices.find(v => v.lang.toLowerCase().startsWith('es-419')) ||
                voices.find(v => v.lang.toLowerCase().startsWith('es')) ||
                voices[0]
            );
        }
        return (
            voices.find(v => v.lang.toLowerCase().startsWith('en-us')) ||
            voices.find(v => v.lang.toLowerCase().startsWith('en-gb')) ||
            voices.find(v => v.lang.toLowerCase().startsWith(lang)) ||
            voices[0]
        );
    }

    stop() {
        this.generation += 1;
        this.speaking = false;
        if (this.isSupported()) {
            try {
                window.speechSynthesis.cancel();
            } catch {
                // ignore browser quirks
            }
        }
        this.notify();
    }

    speak(
        rawText: string,
        opts?: {
            rate?: number;
            lang?: string;
            preferredVoiceUri?: string;
            onDone?: () => void;
        }
    ) {
        if (!this.isSupported()) return;
        const lang = normalizeLangCode(opts?.lang ?? i18next.language);
        let text = cleanTextForSpeech(rawText, lang);
        if (!text) return;

        this.generation += 1;
        let gen = this.generation;

        try {
            window.speechSynthesis.cancel();
        } catch {
            // ignore
        }

        let utt = new SpeechSynthesisUtterance(text);
        let voice = this.pickBestVoiceForLang(lang, opts?.preferredVoiceUri);
        if (voice) {
            utt.voice = voice;
            utt.lang = voice.lang;
        } else {
            utt.lang = getLangMeta(lang).speechLang;
        }
        utt.rate = opts?.rate ?? 1.05;
        utt.pitch = 1.0;

        this.speaking = true;
        this.notify();

        utt.onend = () => {
            if (gen !== this.generation) return;
            this.speaking = false;
            this.notify();
            opts?.onDone?.();
        };
        utt.onerror = () => {
            if (gen !== this.generation) return;
            this.speaking = false;
            this.notify();
        };

        window.speechSynthesis.speak(utt);
    }
}

export const sharedVoiceNarrator = new VoiceNarrator();
