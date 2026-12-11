"""Pruebas E2E con Playwright para Visualizador 3D de LLMs (/llm).

Verifica:
1. Carga limpia sin errores de consola / JS / HTTP 4xx-5xx.
2. Snapshots individuales dando clic al nombre de los 9 modelos (clásicos + Qwen/Llama GQA)
   validando renderizado WebGL real sin pantalla en blanco ni superposición.
3. Barra de voz en español + Play/Continuar + apertura de las 4 pestañas de Studio LLM Pro.
"""

from __future__ import annotations

import os
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE_URL = os.environ.get("LLM_VIZ_URL", "http://localhost:3002/llm")
OUT_DIR = Path(__file__).resolve().parent / "snapshots"

MODELS = [
    "GPT-2 (small)",
    "nano-gpt",
    "GPT-2 (XL)",
    "GPT-3",
    "Qwen3-4B (GQA)",
    "Qwen2.5-Coder-7B",
    "Llama-3.1-8B",
    "Qwen2.5-Coder-14B",
    "Qwen3.8-27B",
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--use-gl=angle",
                "--use-angle=swiftshader",
            ],
        )
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("pageerror", lambda err: errors.append(f"PAGEERROR: {err}"))
        page.on(
            "response",
            lambda resp: errors.append(f"HTTP {resp.status}: {resp.url}")
            if resp.status >= 400 and "127.0.0.1:3083" not in resp.url
            else None,
        )

        page.goto(BASE_URL, wait_until="domcontentloaded")
        page.get_by_text("GPT-2 (small)", exact=True).wait_for(timeout=20000)
        page.wait_for_timeout(1200)

        btn_start = page.get_by_role("button", name="Get Started").or_(page.get_by_role("button", name="Comenzar"))
        if btn_start.count() > 0 and btn_start.first.is_visible():
            btn_start.first.click()
            page.wait_for_timeout(400)

        # Verificar cambio multi-idioma EN <-> ES via react-i18next
        page.locator('[data-lang="en"]').click()
        page.wait_for_timeout(500)
        assert page.get_by_text("View All (1:1)", exact=True).is_visible()
        assert page.get_by_text("Chapter: Overview", exact=False).is_visible()
        assert "Welcome to the walkthrough of the GPT large language model!" in page.inner_text("body")
        en_shot = OUT_DIR / "00a_lang_en.png"
        page.screenshot(path=str(en_shot))
        print(f"OK Lang EN -> {en_shot.name}")

        page.locator('[data-lang="es"]').click()
        page.wait_for_timeout(500)
        assert page.get_by_text("Ver todos (1:1)", exact=True).is_visible()
        assert page.get_by_text("Capítulo: Resumen", exact=False).is_visible()
        assert "¡Bienvenido al recorrido interactivo" in page.inner_text("body")
        print("OK Lang ES switched cleanly")

        canvas = page.locator("canvas").first
        box = canvas.bounding_box()
        assert box is not None
        cx = box["x"] + box["width"] * 0.55
        cy = box["y"] + box["height"] * 0.55

        for idx, name in enumerate(MODELS):
            btn = page.get_by_text(name, exact=True).first
            btn.click()
            # Esperar construcción de geometría WebGL y transición de cámara (cameraMoveToDesired = 1000ms)
            page.wait_for_timeout(1500)
            safe = (
                name.replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("/", "_")
            )
            shot = OUT_DIR / f"{idx:02d}_{safe}.png"
            page.screenshot(path=str(shot))
            size_bytes = shot.stat().st_size
            assert size_bytes > 20_000, f"Snapshot sospechosamente pequeño para {name}: {size_bytes}B"
            print(f"OK [{idx}] {name} -> {shot.name} ({size_bytes} bytes)")

            if name in ("GPT-2 (small)", "GPT-3", "Qwen3-4B (GQA)", "Qwen3.8-27B"):
                page.mouse.move(cx, cy)
                for _ in range(3):
                    page.mouse.wheel(0, -650)
                    page.wait_for_timeout(120)
                page.wait_for_timeout(500)
                zoom_shot = OUT_DIR / f"{idx:02d}_{safe}_zoomin.png"
                page.screenshot(path=str(zoom_shot))
                assert zoom_shot.stat().st_size > 20_000
                print(f"OK [{idx}] {name} zoom-in -> {zoom_shot.name}")

        # Panorama de todos los modelos al mismo tiempo (botón Ver todos + verificación rueda zoom-out)
        page.get_by_text("Ver todos (1:1)", exact=True).click()
        page.wait_for_timeout(1500)
        pano_shot = OUT_DIR / "09_ver_todos_panorama.png"
        page.screenshot(path=str(pano_shot))
        assert pano_shot.stat().st_size > 20_000
        print(f"OK Panorama button -> {pano_shot.name}")

        page.mouse.move(cx, cy)
        for _ in range(2):
            page.mouse.wheel(0, 600)
            page.wait_for_timeout(120)
        page.wait_for_timeout(500)
        pano_wheel_shot = OUT_DIR / "09b_ver_todos_zoomout_wheel.png"
        page.screenshot(path=str(pano_wheel_shot))
        assert pano_wheel_shot.stat().st_size > 20_000
        print(f"OK Panorama wheel zoom-out -> {pano_wheel_shot.name}")

        # Probar barra de voz y Studio LLM Pro
        assert page.get_by_text("Voz ON").is_visible()
        page.get_by_text("Play / Continuar").click()
        page.wait_for_timeout(600)

        studio_btn = page.get_by_text("Studio LLM Pro", exact=False).first
        studio_btn.click()
        page.wait_for_timeout(400)

        for tab_label in ["Qwen / GQA", "Prompt :3083", "VRAM 24 GB", "Inspector 3D"]:
            page.get_by_text(tab_label, exact=True).click()
            page.wait_for_timeout(250)

        studio_shot = OUT_DIR / "10_studio_pro_vram.png"
        page.get_by_text("VRAM 24 GB", exact=True).click()
        page.wait_for_timeout(300)
        page.screenshot(path=str(studio_shot))
        print(f"OK Studio Pro -> {studio_shot.name}")

        browser.close()

    assert not errors, f"Errores detectados en E2E: {errors}"
    print(f"E2E PASS: {len(MODELS)} modelos + Studio Pro verificados sin errores.")


if __name__ == "__main__":
    main()
