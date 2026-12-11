'use client';
import Link from "next/link";
import React from "react";
import { useTranslation } from "react-i18next";

export const Header: React.FC<{
    title: React.ReactNode;
    children?: React.ReactNode;
    rightExtra?: React.ReactNode;
}> = ({ title, children, rightExtra }) => {
    const { t } = useTranslation();

    return <div className="flex justify-between items-center px-2 py-1 bg-blue-950 text-white h-[2.0rem] flex-shrink-0">
        <div className="flex items-center">{children}</div>
        {title && <div className="text-xl">{title}</div>}
        <div className="flex items-center gap-3">
            {rightExtra}
            <div className="hover:underline">
                <Link href={"/"}>{t('header.home')}</Link>
            </div>
        </div>
    </div>;

};
