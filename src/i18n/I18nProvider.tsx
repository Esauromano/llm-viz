'use client';

import React, { useEffect } from 'react';
import { I18nextProvider, useTranslation } from 'react-i18next';
import clsx from 'clsx';
import i18next, { LANG_STORAGE_KEY, normalizeLangCode, SUPPORTED_LANGUAGES, SupportedLangCode } from './config';

export const I18nProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
    useEffect(() => {
        try {
            const saved = window.localStorage.getItem(LANG_STORAGE_KEY);
            const target = normalizeLangCode(saved || window.navigator.language);
            if (target !== i18next.language) {
                void i18next.changeLanguage(target);
            }
            document.documentElement.lang = target;
        } catch {
            // ignore storage access issues
        }

        const handleLangChange = (lng: string) => {
            const normalized = normalizeLangCode(lng);
            try {
                window.localStorage.setItem(LANG_STORAGE_KEY, normalized);
            } catch {
                // ignore
            }
            if (typeof document !== 'undefined') {
                document.documentElement.lang = normalized;
            }
        };

        i18next.on('languageChanged', handleLangChange);
        return () => {
            i18next.off('languageChanged', handleLangChange);
        };
    }, []);

    return <I18nextProvider i18n={i18next}>{children}</I18nextProvider>;
};

export const LanguageSwitcher: React.FC<{ className?: string }> = ({ className }) => {
    const { i18n, t } = useTranslation();
    const active = normalizeLangCode(i18n.resolvedLanguage || i18n.language);

    const setLang = (code: SupportedLangCode) => {
        if (code !== active) {
            void i18n.changeLanguage(code);
        }
    };

    return (
        <div
            className={clsx('inline-flex items-center rounded bg-blue-900/80 border border-blue-700 p-0.5 text-xs', className)}
            role="group"
            aria-label={t('header.languageAria')}
        >
            {SUPPORTED_LANGUAGES.map(lang => (
                <button
                    key={lang.code}
                    type="button"
                    data-lang={lang.code}
                    onClick={() => setLang(lang.code)}
                    title={lang.nativeName}
                    className={clsx(
                        'px-2 py-0.5 rounded font-semibold transition-colors cursor-pointer',
                        active === lang.code
                            ? 'bg-amber-400 text-slate-950'
                            : 'text-blue-100 hover:bg-blue-800'
                    )}
                >
                    {lang.shortLabel}
                </button>
            ))}
        </div>
    );
};
