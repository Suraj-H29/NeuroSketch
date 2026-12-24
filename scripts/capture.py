"""Record the live local application using real Playwright pointer events."""

import argparse
import logging
import re
from pathlib import Path
from time import monotonic

from playwright.sync_api import sync_playwright

from scripts.local import serve
from scripts.publication import experiments, readouts, MISSES, LAB

OUT = Path("artifacts")
RAW = OUT / "raw"
SHOTS = Path("docs/screenshots")
# Headless recordings omit the OS pointer. Draw only its position and pressed state.
POINTER = """
window.addEventListener('DOMContentLoaded', () => {
  const dot = document.createElement('div');
  dot.style.cssText = 'pointer-events:none;position:fixed;z-index:9999;width:16px;height:16px;' +
    'border:2px solid white;border-radius:50%;background:#cd461b;left:-30px;top:-30px;' +
    'box-shadow:0 1px 5px #0005,0 0 0 5px #cd461b28;transform:translate(-50%,-50%)';
  document.body.append(dot);
  addEventListener('pointermove', e => {
    dot.style.left = e.clientX + 'px';
    dot.style.top = e.clientY + 'px';
  }, true);
  addEventListener('pointerdown', () => dot.style.background = '#08776d', true);
  addEventListener('pointerup', () => dot.style.background = '#cd461b', true);
});
"""


def capture_screens(browser, url):
    for directory in (SHOTS, MISSES, LAB):
        directory.mkdir(parents=True, exist_ok=True)
    page = browser.new_page(viewport=dict(width=1440, height=1000), device_scale_factor=1.5)
    for name, path in [('digit-playground', ''), ('checkpoint-comparison', 'compare'), ('model-report', 'report'),
                       ('playground-dark', ''), ('mobile-playground', ''), ('mobile-checkpoint-comparison', 'compare')]:
        if name == 'mobile-playground':
            page.set_viewport_size(dict(width=390, height=844))
        page.goto(url + path, wait_until="networkidle")
        if name in ['playground-dark', 'mobile-playground']:
            page.click('#theme')
        page.wait_for_timeout(400)
        page.screenshot(path=SHOTS / f'{name}.png', full_page=True)
        if name == 'digit-playground':
            page.click('#expand')
            page.locator('dialog #graph g[tabindex]').last.focus()
            page.wait_for_timeout(300)
            page.locator('dialog').screenshot(path=SHOTS / 'network-inspector.png')
            page.keyboard.press('Escape')
    page.close()
    readouts(browser, url)


def portrait_zoom(route):
    """Render the responsive 540 × 960 layout at 2× directly into the video.

    Chromium records CSS pixels even on a high-DPI screen. Scale its stylesheet
    breakpoints and viewport units with page zoom so text stays sharp at 1080p.
    """
    response = route.fetch()
    css = re.sub(r'max-width:(\d+)px', lambda m: f'max-width:{int(m[1])*2}px', response.text())
    css = re.sub(r'([0-9.]+)(v[wh])', lambda m: f'{float(m[1])/2}{m[2]}', css)
    css += '\nhtml {zoom:2}'
    route.fulfill(response=response, body=css)


def record(browser, url, portrait):
    name = 'portrait' if portrait else 'landscape'
    RAW.mkdir(parents=True, exist_ok=True)
    size = dict(width=1080, height=1920) if portrait else dict(width=1920, height=1080)
    context = browser.new_context(viewport=size, device_scale_factor=1,
                                  record_video_dir=RAW, record_video_size=size)
    pointer = POINTER
    if portrait:
        pointer = pointer.replace('e.clientX', 'e.clientX/2').replace('e.clientY', 'e.clientY/2')
    context.add_init_script(pointer)
    page = context.new_page()
    if portrait:
        page.route("**/static/style.css", portrait_zoom)
    page.set_default_timeout(6000)
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    video = page.video
    start = monotonic()

    def until(t):
        page.wait_for_timeout(max(0, 1000 * (start+t-monotonic())))

    def box(selector):
        rect = page.locator(selector).first.bounding_box()
        return rect["x"] + rect["width"]/2, rect["y"] + rect["height"]/2

    def move(point, duration=0.95):
        x, y = point
        page.mouse.move(x, y, steps=round(duration*19))

    def click(selector):
        move(box(selector))
        page.mouse.down()
        page.wait_for_timeout(140)
        page.mouse.up()

    def frame(selector, offset):
        page.eval_on_selector(selector, """(el, offset) =>
            window.scrollBy({top: el.getBoundingClientRect().top - offset, behavior:'smooth'})""", offset * (2 if portrait else 1))
        page.wait_for_timeout(900)

    try:
        page.goto(url, wait_until="networkidle")
        page.mouse.move(size['width']*.78, 102)
        until(3)
        click('#clear')
        until(4.6)
        rect = page.locator('#ink').bounding_box()
        # Sample the length of a smooth hand-authored path, then draw it with
        # pointer events. No direct updates to the app's pixels or model values.
        points = page.evaluate("""() => {
          const path = document.createElementNS('http://www.w3.org/2000/svg','path');
          path.setAttribute('d','M91 107 C118 31 251 45 207 121 C183 162 117 209 87 247 Q145 240 236 246');
          return Array.from({length:151}, (_,i) => {
            const p = path.getPointAtLength(i * path.getTotalLength()/150);
            return [p.x,p.y];
          });
        }""")
        def position(pt):
            return (rect['x'] + rect['width'] * pt[0]/320, rect['y'] + rect['height'] * pt[1]/320)
        move(position(points[0]))
        page.mouse.down()
        began = monotonic()
        i = 0
        while i < 150:
            # Keep pace even if a high-resolution frame takes longer to encode.
            i = min(150, max(i + 1, round((monotonic() - began) * 150/6.5)))
            page.mouse.move(*position(points[i]))
            page.wait_for_timeout(max(0, (began + i * 6.5/150 - monotonic()) * 1000))
        page.mouse.up()
        page.locator('.prediction[aria-busy="false"]').wait_for()
        print(name, 'drawing', round(monotonic()-start,1), page.inner_text('#winner'), flush=True)
        until(13)
        if portrait:
            frame('.primary', 24)
        move(box('#distribution li.best'))
        until(16)
        if portrait:
            frame('.network', 64)
        output = page.locator('#graph g[tabindex]').last.bounding_box()
        graph = page.locator('#graph').bounding_box()
        if output['x'] > graph['x'] + graph['width'] or output['y'] > graph['y'] + graph['height']:
            raise RuntimeError('Network output is outside the visible graph')
        move(box('#graph g[tabindex]:nth-last-child(19)'))
        until(19.5)
        if portrait:
            frame('.hidden', 110)
        move(box('#units button:nth-child(54)'))
        until(22.5)
        move(box('#saliency'))
        until(25.8)
        if portrait:
            frame('header', 0)
        click('nav a[href="/compare"]')
        page.locator('.model[aria-busy="false"]').first.wait_for()
        if portrait:
            frame('.model', 85)
        print(name, 'comparison', round(monotonic()-start,1), page.locator('.model .winner').all_text_contents(), flush=True)
        for t, stage in zip((29,32,35),('untrained','baseline','improved')):
            until(t)
            move(box(f'[data-stage="{stage}"] .confidence'), .75)
        until(37)
        move(box('[data-stage="improved"] .gradient'))
        until(39)
        if portrait:
            frame('header', 0)
        click('nav a[href="/report"]')
        page.wait_for_selector('.report')
        print(name, 'report', round(monotonic()-start,1), flush=True)
        until(42.5)
        move(box('.stages'))
        until(45.2)
        frame('.plots', 45)
        move(box('.plots img'))
        page.wait_for_timeout(900)
        until(48.5)
        move(box('.source a'))
        until(52)
        if errors:
            raise RuntimeError(errors)
    finally:
        context.close()
    video.save_as(RAW / f'{name}.webm')
    video.delete()
    print(name, 'captured', round(monotonic()-start,1), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('tasks', nargs='*', default=['screens', 'landscape', 'portrait'])
    tasks = parser.parse_args().tasks
    logging.getLogger('werkzeug').setLevel(logging.ERROR)
    with serve() as url, sync_playwright() as driver:
        browser = driver.chromium.launch()
        for task in tasks:
            if task == 'screens':
                capture_screens(browser, url)
            elif task == 'experiments':
                experiments(browser)
            elif task in ('landscape', 'portrait'):
                record(browser, url, task == 'portrait')
            else:
                parser.error('Choose screens, experiments, landscape or portrait')
        browser.close()


if __name__ == '__main__':
    main()
