/**
 * Narrador por voz en español sincronizado con el walkthrough 3D usando Web Speech API.
 * 100% local en navegador (voces nativas de macOS/Chrome/Safari, sin costo ni claves API).
 */

export interface IVoiceOption {
    name: string;
    lang: string;
    voiceURI: string;
    isSpanish: boolean;
}

export function cleanTextForSpeech(raw: string): string {
    if (!raw) return '';
    return raw
        .replace(/[`*_#]/g, ' ')
        .replace(/Q·Kᵀ/g, 'Q por K transpuesta')
        .replace(/Q\s*×\s*K\^?T/gi, 'Q por K transpuesta')
        .replace(/\bW_Q\b/g, 'matriz W Q')
        .replace(/\bW_K\b/g, 'matriz W K')
        .replace(/\bW_V\b/g, 'matriz W V')
        .replace(/\bGQA\b/g, 'G Q A')
        .replace(/\bMHA\b/g, 'M H A')
        .replace(/\bMLP\b/g, 'M L P')
        .replace(/\bRMSNorm\b/g, 'R M S Norm')
        .replace(/\bLayerNorm\b/g, 'Layer Norm')
        .replace(/\bSwiGLU\b/g, 'Swi G L U')
        .replace(/\bRoPE\b/g, 'RoPE')
        .replace(/\bKV[- ]?Cache\b/gi, 'caché K V')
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

    getAvailableVoices(): SpeechSynthesisVoice[] {
        if (!this.isSupported()) return [];
        let voices = window.speechSynthesis.getVoices() || [];
        return [...voices].sort((a, b) => {
            let aEs = a.lang.toLowerCase().startsWith('es') ? 0 : 1;
            let bEs = b.lang.toLowerCase().startsWith('es') ? 0 : 1;
            if (aEs !== bEs) return aEs - bEs;
            let aMx = a.lang.toLowerCase().includes('mx') || a.lang.toLowerCase().includes('419') ? 0 : 1;
            let bMx = b.lang.toLowerCase().includes('mx') || b.lang.toLowerCase().includes('419') ? 0 : 1;
            if (aMx !== bMx) return aMx - bMx;
            return a.name.localeCompare(b.name);
        });
    }

    pickBestSpanishVoice(preferredUri?: string): SpeechSynthesisVoice | null {
        let voices = this.getAvailableVoices();
        if (!voices.length) return null;
        if (preferredUri) {
            let found = voices.find(v => v.voiceURI === preferredUri);
            if (found) return found;
        }
        return (
            voices.find(v => v.lang.toLowerCase().startsWith('es-mx')) ||
            voices.find(v => v.lang.toLowerCase().startsWith('es-419')) ||
            voices.find(v => v.lang.toLowerCase().startsWith('es')) ||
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
            preferredVoiceUri?: string;
            onDone?: () => void;
        }
    ) {
        if (!this.isSupported()) return;
        let text = cleanTextForSpeech(rawText);
        if (!text) return;

        this.generation += 1;
        let gen = this.generation;

        try {
            window.speechSynthesis.cancel();
        } catch {
            // ignore
        }

        let utt = new SpeechSynthesisUtterance(text);
        let voice = this.pickBestSpanishVoice(opts?.preferredVoiceUri);
        if (voice) {
            utt.voice = voice;
            utt.lang = voice.lang;
        } else {
            utt.lang = 'es-MX';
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
