import React from 'react';
import { LayerView } from '@/src/llm/LayerView';
import { InfoButton } from '@/src/llm/WelcomePopup';

export const metadata = {
  title: 'Visualización 3D de LLMs — Qwen · Voz ES · VRAM',
  description: 'Visualización interactiva 3D de Transformers/LLMs con narración por voz en español, arquitecturas modernas Qwen3/Llama, calculadora VRAM y conexión local a :3083.',
};

import { Header } from '@/src/homepage/Header';

export default function Page() {
    return <>
        <Header title="Visualizador 3D de LLMs">
            <InfoButton />
        </Header>
        <LayerView />
        <div id="portal-container"></div>
    </>;
}
