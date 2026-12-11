import i18next from 'i18next';
import { initReactI18next } from 'react-i18next';
import en from './locales/en.json';
import es from './locales/es.json';

export const LANG_STORAGE_KEY = 'llm_viz_lang';

export interface ISupportedLanguage {
    code: 'en' | 'es';
    shortLabel: string;
    nativeName: string;
    speechLang: string;
    dateLocale: string;
}

export const SUPPORTED_LANGUAGES: ISupportedLanguage[] = [
    {
        code: 'en',
        shortLabel: 'EN',
        nativeName: 'English',
        speechLang: 'en-US',
        dateLocale: 'en-US',
    },
    {
        code: 'es',
        shortLabel: 'ES',
        nativeName: 'Español',
        speechLang: 'es-MX',
        dateLocale: 'es-MX',
    },
];

export type SupportedLangCode = ISupportedLanguage['code'];

export function normalizeLangCode(raw?: string | null): SupportedLangCode {
    if (!raw) return 'en';
    const lower = raw.toLowerCase();
    if (lower.startsWith('es')) return 'es';
    return 'en';
}

export function getLangMeta(raw?: string | null): ISupportedLanguage {
    const code = normalizeLangCode(raw);
    return SUPPORTED_LANGUAGES.find(l => l.code === code) ?? SUPPORTED_LANGUAGES[0];
}

if (!i18next.isInitialized) {
    i18next
        .use(initReactI18next)
        .init({
            resources: {
                en: { translation: en },
                es: { translation: es },
            },
            lng: 'en',
            fallbackLng: 'en',
            supportedLngs: ['en', 'es'],
            interpolation: {
                escapeValue: false,
            },
            react: {
                useSuspense: false,
            },
        });
}

export default i18next;
