# Extension — Known Issues (Deferred)

> Findings from the 2026-09-21 code review of the extension audit patch
> (`fix(extension): consistency corrections...` + `fix(extension): harden
> navigation...`). Fixed items are in the commits; the items below were
> deliberately deferred. Revisit before the thesis defense / final build.

## 1. Pre-emptive blocking is best-effort only

`webNavigation.onBeforeNavigate` does not cancel the in-flight request: the
page may start loading (and run scripts) while the model initializes and
scores, and a >80% verdict then replaces the tab. Truly blocking before any
page code runs needs `declarativeNetRequest` rules or a cached verdict.
The comment in `background.js` states this limitation.

## 2. Service-worker lifetime loses per-tab state

`pendingWarnings`, `scansInFlight` and `sessionBypass` live in the MV3
service-worker memory. Chrome terminates the worker after ~30s idle, so a
pending warning or a bypass added just before termination can be lost.
Mitigation if it matters: `chrome.storage.session`. In practice the window
is small (the blocked-page message wakes the worker; the user navigates
immediately).

## 3. Bypass keys on the exact URL string

`sessionBypass` matches the URL string exactly. If the browser upgrades
`http` to `https`, or a redirect hop changes scheme/trailing slash between
the blocked URL and the next navigation, the bypass is not consumed and the
redirect can be blocked again. Also, a bypass is consumed by whichever tab
navigates to that URL first, not necessarily the tab that requested it.

## 4. Redirect targets get scored twice

A warning-band URL whose final URL differs (server redirect) is scored once
in `onBeforeNavigate` and once in `onCompleted`. This is intentional
coverage (the final URL was previously never scored) but doubles the cost
for the warming path. A small verdict cache would remove the duplicate.

## 5. Whitelist is static + user list only

The static `WHITELIST` in `utils.js` covers popular domains. `Trust Site`
adds a bare hostname to `chrome.storage.local`; there is no expiry or
review UI beyond the popup list.

## 6. The warning banner lives in the page's DOM

`content.js` injects the 60–80% banner into the visited page, so the page's own
script can hide or remove it. Since 2026-11-15 the two Trust Site handlers require
`event.isTrusted`, so a page can no longer whitelist itself by dispatching a
synthetic click; it can still remove the banner. A closed shadow root would not
stop removal either. The block page (>80%) is an extension page and is not
affected.

## 7. `web_accessible_resources` is wider than needed

`blocked.html`, the model files and the JSON files are web-accessible for
`<all_urls>`. The service worker and extension pages can read their own files
without that entry, so it mainly lets any site detect the extension and frame
`blocked.html` (clickjacking surface for Trust Site / Continue). Narrowing or
removing the entry needs a manual re-test of the redirect to `blocked.html`,
`bench.html` and the popup; not done yet.

## 8. A server redirect from a safe-looking URL is not scored again

`onCompleted` scores the final URL only when the first URL left a pending
warning (60–80% band). If the first URL scored 60% or lower (a link shortener,
for example) and the server then redirects (HTTP 3xx) to another address, the
final URL is never scored. Redirects made by the page itself (JavaScript, meta
refresh) start a new navigation and are scanned. Confirmed on 2026-12-23 with a
stubbed-Chrome test: first URL 10%, final URL 98%, no block page. A fix would
remember the last scanned URL per tab and score the final URL whenever it
differs. The offline results are not affected (they score frozen URL lists); in
the external phishing sample, 4 of 500 URLs redirect to another address.

## Verification

- `node --test tests/extension_navigation.test.mjs` (9 tests, stubbed Chrome)
- Python feature parity: `pytest tests/test_features_parity.py` (passes, 12 tests)
- Manual Chrome checks: 13 black-box cases passed on Chrome 157 (2026-11-15), see
  `browser_bench/manual_findings.md`.
