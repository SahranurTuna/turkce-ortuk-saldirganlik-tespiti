# Gradio arayuzunun ekran goruntuleri (gercek model ciktisi). Uygulama 127.0.0.1:7861'de calisiyor olmali.
import sys, time, os
from playwright.sync_api import sync_playwright
sys.stdout.reconfigure(encoding="utf-8")
O = sys.argv[1]; os.makedirs(O, exist_ok=True)
ORN = {"arayuz_normal.png": "Bugün kahvaltıda annemle uzun uzun sohbet ettik, çok güzel bir gündü.",
       "arayuz_acik.png": "Sen tam bir geri zekalısın, ağzını açma bir daha.",
       "arayuz_ortuk.png": "Ne kadar da zekisin, bu kadar basit bir işi üç günde bitirmen gerçekten büyük başarı."}
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    pg = b.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
    for ad, t in ORN.items():
        pg.goto("http://127.0.0.1:7861/"); pg.wait_for_selector("textarea")
        pg.locator("textarea").first.fill(t)
        pg.get_by_role("button", name="Yorumu Analiz Et").click()
        pg.wait_for_function("() => [...document.querySelectorAll('textarea')].some((x,i)=>i>0 && x.value.length>0)", timeout=60000)
        time.sleep(1.5)
        pg.screenshot(path=os.path.join(O, ad), full_page=True)
        print(ad, [x.input_value() for x in pg.locator("textarea").all()][1])
    b.close()
