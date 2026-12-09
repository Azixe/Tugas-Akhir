// Popup: manual scan, model choice and the user whitelist.
// Inference runs in background.js; the popup only sends it messages.

const $ = id => document.getElementById(id);
const MODEL_NAMES = { rf: 'Random Forest', xgb: 'XGBoost', catboost: 'CatBoost' };
let currentUrl = '';

function send(msg) {
    return chrome.runtime.sendMessage(msg).catch(e => ({ error: e.message }));
}

// --- Whitelist (chrome.storage.local, also read by background.js) ---

async function getWhitelist() {
    const { userWhitelist = [] } = await chrome.storage.local.get('userWhitelist');
    return userWhitelist;
}

async function saveWhitelist(list) {
    await chrome.storage.local.set({ userWhitelist: list });
    showWhitelist(list);
}

async function addDomain(value) {
    if (!normalizeDomain(value)) return;
    const list = [...await getWhitelist(), value].map(normalizeDomain).filter(Boolean);
    await saveWhitelist([...new Set(list)]);
}

async function removeDomain(domain) {
    await saveWhitelist((await getWhitelist()).filter(d => d !== domain));
}

function showWhitelist(list) {
    const ul = $('wl-list');
    ul.textContent = list.length ? '' : 'No whitelisted domains';
    for (const domain of list) {
        const li = document.createElement('li');
        li.textContent = domain;            // text, not HTML
        const del = document.createElement('button');
        del.textContent = '×';
        del.onclick = () => removeDomain(domain);
        li.append(del);
        ul.append(li);
    }
}

// --- Scan ---

// Same thresholds as background.js: phishing probability, strict ">".
function verdictFor(p) {
    if (p > 80) return ['PHISHING', 'High Risk', 'danger'];
    if (p > 60) return ['SUSPICIOUS', 'Medium Risk', 'warning'];
    return ['SAFE', 'Low Risk', 'safe'];
}

async function scan() {
    $('btn-scan').disabled = true;
    $('result').style.display = 'none';
    $('status').textContent = 'Scanning...';

    const r = await send({ action: 'scan', url: currentUrl });
    $('btn-scan').disabled = false;
    if (!r || r.error) {
        $('status').textContent = 'Error: ' + (r?.error || 'No response');
        return;
    }

    const p = r.phishingProbability;
    const [verdict, risk, cls] = verdictFor(p);
    $('status').textContent = '';
    $('verdict').textContent = verdict;
    $('risk').textContent = `${risk} (${p.toFixed(1)}%)`;
    $('info').textContent = `${MODEL_NAMES[r.model]} · ${r.inferenceTime.toFixed(1)} ms`;
    $('result').className = cls;
    $('result').style.display = 'block';
}

async function switchModel() {
    const model = $('model').value;
    $('btn-scan').disabled = true;
    $('result').style.display = 'none';
    $('status').textContent = `Loading ${MODEL_NAMES[model]}...`;

    const r = await send({ action: 'switchModel', model });
    $('status').textContent = r?.success ? `${MODEL_NAMES[model]} ready` : 'Error switching model';
    $('btn-scan').disabled = !(r?.success && currentUrl.startsWith('http'));
}

// --- Start ---

document.addEventListener('DOMContentLoaded', async () => {
    $('model').onchange = switchModel;
    $('btn-scan').onclick = scan;
    $('btn-add').onclick = async () => {
        await addDomain($('wl-input').value);
        $('wl-input').value = '';
    };
    $('btn-add-current').onclick = () => addDomain(currentUrl);

    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    currentUrl = tab?.url || '';
    $('url').textContent = currentUrl || 'No URL';
    if (currentUrl.startsWith('http')) $('btn-scan').disabled = false;
    else $('status').textContent = 'No scannable URL';

    const r = await send({ action: 'getModel' });
    if (r?.model) $('model').value = r.model;
    showWhitelist(await getWhitelist());
});
