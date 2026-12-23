"""Optional Chromium UI smoke test against a running real backend.

Run: python tests/browser_smoke.py (with backend serving ui/dist).
Data in intercepted success responses is isolated UI test-only, not production output.
"""
from io import BytesIO
import base64
import os

from PIL import Image
from playwright.sync_api import sync_playwright, expect

buf = BytesIO()
Image.new("L", (64, 32), 90).save(buf, format="PNG")
data = buf.getvalue()
img = "data:image/png;base64," + base64.b64encode(data).decode()
source = {"original": img, "model": {"arch": "test fixture"}, "device": "cpu"}
cls = source | {"predicted_class": "Stone", "confidence": .8,
                "probabilities": {"Cyst": .1, "Normal": .05, "Stone": .8, "Tumor": .05}}
seg = source | {"mask": img, "overlay": img, "contours": img, "boxes": img,
                "regions": [], "region_count": 0, "foreground_pixels": 0, "threshold": .1,
                "coordinate_convention": "test coordinates", "resized_input": True}
cam = {"target_class": "Stone", "target_score": 1.2, "target_layer": "layer4.2",
       "heatmap": img, "cam_overlay": img, "note": "Test-only response"}

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"),
                               args=["--no-sandbox"])
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("APP_URL", "http://127.0.0.1:8000"))
    expect(page.get_by_text("Backend connected")).to_be_visible(timeout=15000)
    if os.getenv("SCREENSHOT_PATH"):
        page.screenshot(path=os.environ["SCREENSHOT_PATH"], full_page=True)
    page.get_by_role("button", name="Classification", exact=True).click()
    expect(page.get_by_role("button", name="Run classification")).to_be_disabled()
    page.locator("input[type=file]").set_input_files({"name":"bad.txt","mimeType":"text/plain","buffer":b"bad"})
    expect(page.get_by_role("alert")).to_contain_text("Choose a nonempty")
    page.locator("input[type=file]").set_input_files({"name":"test.png","mimeType":"image/png","buffer":data})
    expect(page.get_by_role("button", name="Run classification")).to_be_enabled()
    page.get_by_role("button", name="Run classification").click()
    expect(page.get_by_role("alert")).to_contain_text("Missing checkpoint", timeout=15000)
    # UI success branches exercised with explicit fixtures via browser interception only.
    page.route("**/api/classification/predict", lambda route: route.fulfill(json=cls))
    page.get_by_role("button", name="Run classification").click()
    expect(page.get_by_text("Model score: 80.00%")).to_be_visible()
    page.get_by_role("button", name="Segmentation", exact=True).click()
    page.route("**/api/segmentation/predict", lambda route: route.fulfill(json=seg))
    page.get_by_role("button", name="Run segmentation").click()
    expect(page.get_by_text("No region exceeded the threshold.")).to_be_visible()
    page.get_by_label("Overlay mode").select_option("boxes")
    expect(page.get_by_alt_text("Region visualization")).to_be_visible()
    page.get_by_role("button", name="Explainability", exact=True).click()
    page.route("**/api/explainability/classification", lambda route: route.fulfill(json=cls|cam))
    page.get_by_role("button", name="Generate Grad-CAM").click()
    expect(page.get_by_alt_text("Grad-CAM heatmap")).to_be_visible()
    page.get_by_role("button", name="Segmentation", exact=True).last.click()
    page.route("**/api/explainability/segmentation", lambda route: route.fulfill(
        json=seg|cam|{"selected_pixels": 13108, "used_fallback":True, "target_layer":"dec1"}))
    page.get_by_role("button", name="Generate Grad-CAM").click()
    expect(page.get_by_text("Empty foreground prediction.", exact=False)).to_be_visible()
    page.set_viewport_size({"width":390,"height":844})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors
    browser.close()
    print("Browser smoke passed: real health and missing-weight error, isolated result and CAM display, validation, mobile layout.")
