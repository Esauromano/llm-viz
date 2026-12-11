'use client';

import React, { useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import { Header } from '@/src/homepage/Header';
import { InfoButton } from '@/src/llm/WelcomePopup';
import { LanguageSwitcher } from '@/src/i18n/I18nProvider';

export const LlmHeader: React.FC = () => {
    const { t, i18n } = useTranslation();

    useEffect(() => {
        if (typeof document !== 'undefined') {
            document.title = t('meta.title');
        }
    }, [t, i18n.language]);

    return (
        <Header title={t('header.llmTitle')} rightExtra={<LanguageSwitcher />}>
            <InfoButton />
        </Header>
    );
};
