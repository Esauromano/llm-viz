import React from 'react';
import { LayerView } from '@/src/llm/LayerView';
import { LlmHeader } from './LlmHeader';

export const metadata = {
  title: 'LLM Visualization — Interactive 3D Transformer & Qwen/Llama Studio',
  description: 'Interactive 3D Visualization of Transformers & LLMs with multi-language walkthrough, voice narration, modern Qwen3/Llama GQA presets, 24GB VRAM calculator, and local server inspector.',
};

export default function Page() {
    return <>
        <LlmHeader />
        <LayerView />
        <div id="portal-container"></div>
    </>;
}
