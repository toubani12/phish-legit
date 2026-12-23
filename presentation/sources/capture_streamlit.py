"""Captures d'écran réelles de l'application Streamlit (lecture seule, aucune modification du projet).
Prérequis : l'app tourne sur http://localhost:8599
Lancer : uv run --with playwright python capture_streamlit.py  (utilise Google Chrome installé)."""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(__file__).parent / "screenshots"
URL = "http://localhost:8599"


def wait_ready(page):
    page.wait_for_selector("text=Phish or Legit", timeout=90000)
    page.wait_for_timeout(1500)
    for _ in range(120):
        if page.locator('[data-testid="stStatusWidget"]').count() == 0 and \
           page.locator("text=Chargement des 4").count() == 0:
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(2500)


def shot(page, name):
    page.screenshot(path=str(OUT / name), full_page=False)
    print("saved", name)


with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    page = b.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1.5)
    page.goto(URL)
    wait_ready(page)
    shot(page, "01_colis_bloque_seuil_val.png")
    page.mouse.wheel(0, 600); page.wait_for_timeout(1500)
    shot(page, "02_colis_bloque_explication_lr.png")
    page.mouse.wheel(0, -2000); page.wait_for_timeout(800)
    page.get_by_role("button", name="Arnaque au lot (style corpus)").click(); wait_ready(page)
    shot(page, "03_arnaque_au_lot.png")
    page.get_by_role("button", name="Alerte banque légitime (Nigeria, ext.)").click(); wait_ready(page)
    shot(page, "04_alerte_banque_legitime.png")
    page.get_by_role("button", name="Légitime avec termes sensibles").click(); wait_ready(page)
    shot(page, "05_legitime_termes_sensibles.png")
    page.get_by_role("button", name="Colis bloqué (smishing moderne)").click(); wait_ready(page)
    page.get_by_text("Référence 0.5").click(); wait_ready(page)
    shot(page, "06_colis_bloque_seuil_05.png")
    page.get_by_text("Optimisé sur validation (par modèle)").click(); wait_ready(page)
    page.get_by_role("tab", name="Test externe & robustesse").click(); wait_ready(page)
    shot(page, "07_onglet_test_externe.png")
    page.get_by_role("tab", name="Limites").click(); wait_ready(page)
    shot(page, "08_onglet_limites.png")
    b.close()
