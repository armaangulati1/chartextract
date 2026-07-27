"""Visit the ChartExtract Streamlit demo so Community Cloud sees browser traffic.

Streamlit Community Cloud puts apps to sleep after 12 hours without traffic,
and a sleeping app shows visitors a wake-up wall instead of the demo. A plain
HTTP request does not count as a visit; the app has to load in a real browser
session. This script opens the app headlessly, clicks the wake button if the
app is asleep, and confirms the app rendered before exiting.

Exit code 0 means the app rendered in this browser session. Whether a rendered
headless session resets Streamlit's idle timer is assumed rather than
documented; a scheduled run that logs "app was asleep" is evidence against it.
"""

import os
import sys

from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

APP_URL = os.environ.get(
    "KEEPALIVE_APP_URL",
    "https://chartextract-f9wfrftqzygappf2pgi3hts.streamlit.app/",
)
# The Community Cloud host page embeds the actual app in this iframe.
APP_IFRAME_SELECTOR = 'iframe[title="streamlitApp"]'
APP_READY_SELECTOR = '[data-testid="stAppViewContainer"]'
WAKE_BUTTON_TEXT = "get this app back up"
# A cold boot reinstalls the app's dependencies and can take several minutes.
FIRST_RENDER_WAIT_MS = 480_000
RETRY_RENDER_WAIT_MS = 240_000


def try_wake(page) -> bool:
    """Click the sleep wall's wake button if present. True if clicked."""
    try:
        page.get_by_text(WAKE_BUTTON_TEXT).first.click(timeout=10_000)
        return True
    except PWTimeout:
        return False
    except Exception as exc:  # e.g. the page navigating out from under the click
        print(f"Wake attempt raised {type(exc).__name__}: {exc}", file=sys.stderr)
        return False


def app_rendered(page, timeout_ms) -> bool:
    try:
        page.frame_locator(APP_IFRAME_SELECTOR).locator(APP_READY_SELECTOR).wait_for(
            timeout=timeout_ms
        )
        return True
    except PWTimeout:
        return False
    except Exception as exc:  # waking reloads frames, which can raise non-timeout errors
        print(f"Render wait raised {type(exc).__name__}: {exc}", file=sys.stderr)
        return False


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            # Two attempts: the wake wall can render after the first button
            # check, and waking reloads the host page, so each attempt starts
            # from a fresh goto to keep the page state simple.
            for attempt, render_wait_ms in ((1, FIRST_RENDER_WAIT_MS), (2, RETRY_RENDER_WAIT_MS)):
                try:
                    page.goto(APP_URL, wait_until="domcontentloaded", timeout=60_000)
                    if try_wake(page):
                        print(f"Attempt {attempt}: app was asleep; clicked the wake button.")
                        page.wait_for_timeout(10_000)
                        page.goto(APP_URL, wait_until="domcontentloaded", timeout=60_000)
                    else:
                        print(f"Attempt {attempt}: no wake button found.")
                    if app_rendered(page, render_wait_ms):
                        # Hold the session briefly before disconnecting.
                        page.wait_for_timeout(15_000)
                        print("App rendered.")
                        return 0
                except Exception as exc:  # keep attempt 2 alive whatever attempt 1 hit
                    print(f"Attempt {attempt} raised {type(exc).__name__}: {exc}", file=sys.stderr)
            print("App did not render.", file=sys.stderr)
            return 1
        finally:
            browser.close()


if __name__ == "__main__":
    sys.exit(main())
