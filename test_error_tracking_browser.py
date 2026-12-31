"""Verify Maresono's Sentry envelopes in Chromium without sending them to Sentry.

Run with Playwright for Python installed and pass the pinned SDK file as argv[1].
"""
import json
import mimetypes
import sys
from pathlib import Path
from urllib.parse import urlparse, unquote


DOCS = Path(__file__).parent / "docs"
ORIGIN = "https://bassimatte.github.io"
INGEST = "o1.ingest.sentry.io"
SDK = "browser.sentry-cdn.com"
SHA = "abcdef1234" * 4
PRIVATE = "maresono-private-value"


def verify(browser, sdk_path):
    # Check the real destination before substituting the offline test DSN.
    config = (DOCS / "error-tracking-config.json").read_text().split("---")[-1]
    destination = urlparse(json.loads(config)["dsn"])
    assert destination.hostname == "o4512627276316672.ingest.de.sentry.io"
    assert destination.path == "/4512695815831632", "Wrong Sentry project for maresono"

    for mode in ("enabled", "blocked", "no-dsn", "bad-dsn", "dnt", "gpc", "other-host"):
        context = browser.new_context()
        base = "https://example.test" if mode == "other-host" else ORIGIN
        captured, sdk_loads, config_reads = [], [], []
        feedback_attempts = 0

        def serve(route):
            nonlocal feedback_attempts
            request = route.request
            url = urlparse(request.url)
            if url.hostname == SDK:
                sdk_loads.append(url.path)
                if mode == 'blocked':
                    return route.abort()
                return route.fulfill(
                    path=sdk_path, content_type="application/javascript",
                    headers={"Access-Control-Allow-Origin": "*"},
                )
            if url.hostname == INGEST:
                if request.method == "POST":
                    envelope = request.post_data
                    headers = request.all_headers()
                    assert "referer" not in headers and "cookie" not in headers
                    event = json.loads(envelope.splitlines()[2])
                    captured.append((envelope, event))
                    if event.get("type") == "feedback":
                        feedback_attempts += 1
                        if feedback_attempts == 1:
                            return route.fulfill(status=503, headers={"Access-Control-Allow-Origin": "*"})
                return route.fulfill(json={}, headers={"Access-Control-Allow-Origin": "*"})
            if request.url.startswith(base + "/maresono/"):
                path = unquote(url.path).removeprefix("/maresono/")
                if path == "error-tracking-config.json":
                    config_reads.append(path)
                    dsn = f"https://{'a' * 32}@{INGEST}/123"
                    if mode == "no-dsn":
                        dsn = ""
                    if mode == "bad-dsn":
                        dsn = dsn.replace(INGEST, "example.org")
                    return route.fulfill(json={"sha": SHA, "dsn": dsn})

                if path == "audio/tracking-test.js":
                    return route.fulfill(content_type="text/javascript", body=f"""
                      setTimeout(() => {{ throw new TypeError('{PRIVATE}'); }}, 0);
                      Promise.reject(new Error('{PRIVATE}'));
                      Promise.reject(new DOMException('{PRIVATE}', 'AbortError'));
                    """)
                file = DOCS / (path or "index.html")
                if file.is_file():
                    return route.fulfill(path=file, content_type=mimetypes.guess_type(file)[0])
            return route.abort()

        if mode == "dnt":
            context.add_init_script("Object.defineProperty(navigator, 'doNotTrack', {value:'1'})")
        if mode == "gpc":
            context.add_init_script("Object.defineProperty(navigator, 'globalPrivacyControl', {value:true})")
        context.route("**/*", serve)
        page = context.new_page()
        page.set_default_timeout(12000)
        if mode == 'enabled':
            page.set_viewport_size({"width": 390, "height": 844})
        page.goto(f"{base}/maresono/?seed={PRIVATE}#{PRIVATE}", wait_until="networkidle")
        if mode == "enabled":
            page.wait_for_function("window.Sentry?.getClient()")

            page.add_script_tag(url=f"{base}/maresono/audio/tracking-test.js?seed={PRIVATE}")
            page.evaluate("""() => {
              const broken = class { constructor() {throw new Error('maresono-private-value')} };
              window.AudioContext = window.OfflineAudioContext = window.Worker = broken;
            }""")
            page.locator("#playBtn").click()
            page.locator("#exportToggle").click()
            page.locator("#exportBtn").click()

            page.wait_for_timeout(350)
            page.evaluate("Sentry.flush(3000)")
            assert len(sdk_loads) == 1
            assert len(captured) == 4, [event for _, event in captured]
            assert {event["tags"]["workflow"] for _, event in captured} == {
                "uncaught", "rejection", "playback", "export",
            }
            for envelope, event in captured:
                assert PRIVATE not in envelope and "breadcrumbs" not in envelope
                assert event["environment"] == "production" and event["release"] == f"maresono@{SHA}"
                assert "request" not in event and "user" not in event
                frames = event["exception"]["values"][0]["stacktrace"]["frames"]
                assert all(frame["filename"].startswith("/maresono/") and "?" not in frame["filename"]
                           for frame in frames)
                assert event["tags"]["instrument"] == "maresono"
                assert event["fingerprint"][1] == "maresono"
                if event["tags"]["workflow"] in ("uncaught", "rejection"):
                    assert any(frame["lineno"] and frame["filename"].endswith("tracking-test.js")
                               for frame in frames)

            page.locator("#infoBtn").click()
            page.locator("#problemBtn").click()
            form = page.locator("#problemForm")
            field = form.locator("textarea")
            submit = form.get_by_role("button", name="Send report")
            status = form.get_by_role("status")
            assert form.evaluate("el => el.scrollWidth <= el.clientWidth")
            field.fill("   ")
            submit.click()
            assert status.text_content() == "Please describe the problem."
            field.fill("Test report")
            submit.click()
            status.get_by_text("Delivery unconfirmed", exact=False).wait_for()
            assert field.input_value() == "Test report"
            submit.click()
            status.get_by_text("Report sent", exact=False).wait_for()
            assert field.input_value() == ""

            assert feedback_attempts == 2
            for envelope, event in captured[-2:]:
                assert PRIVATE not in envelope and "breadcrumbs" not in envelope
                assert event["contexts"]["feedback"]["message"] == "Test report"
                assert event["release"] == f"maresono@{SHA}"

            for _ in range(20):
                page.evaluate("window.maresonoErrors.report('export', new Error('test'))")
            page.evaluate("Sentry.flush(3000)")
            assert len(captured) == 14  # Twelve automatic reports and two feedback attempts.
        else:
            assert len(sdk_loads) == int(mode == "blocked") and not captured
            assert page.locator("#problemRow").is_hidden()
            assert len(config_reads) == int(mode in ("no-dsn", "bad-dsn", "blocked"))
            assert page.evaluate("!window.Sentry")
            if mode == "blocked":
                # Chromium may bypass request routing for audio-thread modules.
                page.evaluate("""source => {
                    const load = AudioWorklet.prototype.addModule;
                    AudioWorklet.prototype.addModule = function () {
                        const url = URL.createObjectURL(new Blob([source], {type:'text/javascript'}));
                        return load.call(this, url).finally(() => URL.revokeObjectURL(url));
                    };
                }""", (DOCS / "audio/ocean-worklet.mjs").read_text())
                page.locator("#playBtn").click()
                page.wait_for_function("isPlaying || /failed|error|unable/i.test(statusText.textContent)")
                assert page.evaluate("isPlaying"), page.locator("#statusText").text_content()
        context.close()
        print(f"{mode}: passed", flush=True)


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright
    from shutil import which
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=which('chromium'))
        verify(browser, Path(sys.argv[1]).resolve())
        browser.close()
