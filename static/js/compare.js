/**
 * compare.js - Side-by-side CBM / SHAP / LIME explanations for one prediction.
 * Methods run one after another: they share one model on the server.
 */

const METHOD_NAMES = { cbm: 'CBM + Grad-CAM', shap: 'SHAP', lime: 'LIME' };
const completed = new Set();
let running = false;

function compareRoot() {
    return document.getElementById('compareRoot');
}

function fmtPct(v, digits = 2) {
    return (v === null || v === undefined) ? 'N/A' : Number(v).toFixed(digits) + '%';
}

function row(label, value) {
    return `<div class="stat-row"><span>${label}</span><span class="stat-val">${value}</span></div>`;
}

function setModelHeader(d) {
    const badge = document.getElementById('modelVerdict');
    const prob = document.getElementById('modelProb');
    const isReal = d.model_verdict === 'REAL';
    badge.className = 'result-badge ' + (isReal ? 'badge-real' : 'badge-fake');
    badge.innerHTML = isReal
        ? '<i class="fa-solid fa-check-circle"></i> REAL'
        : '<i class="fa-solid fa-triangle-exclamation"></i> FAKE';
    prob.innerText = 'P(FAKE) ' + fmtPct(d.model_fake_prob, 4) + ' · log-odds ' + Number(d.model_fake_log_odds).toFixed(2);
}

function consistencyRow(d) {
    // Every method must explain the same prediction as the model header.
    const diff = Math.abs(d.explained_fake_prob - d.model_fake_prob);
    const ok = diff < 0.01;
    const icon = ok ? '<i class="fa-solid fa-circle-check stat-good"></i>'
                    : '<i class="fa-solid fa-circle-xmark stat-bad"></i>';
    return row('Explained P(FAKE)', `${fmtPct(d.explained_fake_prob, 4)} ${icon}`);
}

function renderStats(method, d) {
    let html = consistencyRow(d);
    if (method === 'cbm') {
        html += row('CBM verdict (separate model)', d.cbm_verdict + (d.cbm_fake_prob != null ? ' · P(FAKE) ' + fmtPct(d.cbm_fake_prob, 2) : ''));
        html += row('CBM–detector agreement', fmtPct(d.bottleneck_faithfulness, 1));
        html += row('Spatial leakage', fmtPct(d.spatial_leakage, 1));
        html += '<div class="stat-concepts">' + d.concepts.map(c => {
            const cls = !c.available ? 'badge-unavailable' : (c.status === 'SUSPICIOUS' ? 'badge-anomalous' : 'badge-nominal');
            const val = c.available ? ` ${c.score}%` : '';
            return `<div class="stat-row"><span>${c.name}</span><span class="concept-status-badge ${cls}">${c.status}${val}</span></div>`;
        }).join('') + '</div>';
    } else if (method === 'shap') {
        html += row('Base value (all masked)', d.base_value.toFixed(3));
        html += row('Model output f(x)', d.explained_fake_log_odds.toFixed(3));
        html += row('Additivity error', d.additivity_error.toExponential(1));
        html += row('Model evaluations', d.evaluations);
    } else {
        html += row('Superpixels', d.n_segments);
        html += row('Local model fit R²', d.fit_r2.toFixed(3));
        html += row('Model evaluations', d.evaluations);
        html += '<div class="stat-note">White outlines: the 5 most influential superpixels.</div>';
    }
    html += row('Runtime', d.runtime_s.toFixed(1) + ' s');
    document.getElementById('stats-' + method).innerHTML = html;
}

async function runMethod(method) {
    const root = compareRoot();
    if (!root) return;
    const status = document.getElementById('status-' + method);
    const img = document.getElementById('img-' + method);
    status.style.display = 'flex';
    status.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i>&nbsp; Computing…';

    try {
        const res = await fetch('/api/explain/' + method, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id: root.dataset.imageId, budget: document.getElementById('budgetSelect').value })
        });
        const d = await res.json();
        if (!d.success) throw new Error(d.error || 'Request failed');
        setModelHeader(d);
        img.src = d.heatmap;
        img.classList.remove('compare-pending');
        status.style.display = 'none';
        renderStats(method, d);
        completed.add(method);
        if (completed.size >= 2) refreshAgreement();
    } catch (err) {
        status.innerHTML = '<i class="fa-solid fa-circle-xmark"></i>&nbsp; ' + err.message;
    }
}

async function runAll() {
    if (running) return;
    running = true;
    const btn = document.getElementById('runAllBtn');
    if (btn) btn.disabled = true;
    for (const m of ['cbm', 'shap', 'lime']) {
        await runMethod(m);
    }
    running = false;
    if (btn) btn.disabled = false;
}

async function refreshAgreement() {
    const root = compareRoot();
    const body = document.getElementById('agreementBody');
    try {
        const res = await fetch('/api/agreement', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id: root.dataset.imageId })
        });
        const d = await res.json();
        if (!d.success) throw new Error(d.error);
        let html = '<table class="agreement-table"><thead><tr><th>Pair</th><th>Spearman ρ</th><th>Top-10% overlap (IoU)</th></tr></thead><tbody>';
        d.pairs.forEach(p => {
            html += `<tr><td>${METHOD_NAMES[p.a]} vs ${METHOD_NAMES[p.b]}</td><td>${p.spearman.toFixed(2)}</td><td>${p.top10_iou.toFixed(2)}</td></tr>`;
        });
        html += '</tbody></table>';
        const shares = Object.entries(d.face_share || {});
        if (shares.length) {
            html += '<div class="stat-note">Share of FAKE evidence inside the detected face: ' +
                shares.map(([k, v]) => `${METHOD_NAMES[k]} ${fmtPct(v, 1)}`).join(' · ') + '</div>';
        } else {
            html += '<div class="stat-note">No face detected, so face/background shares are not shown.</div>';
        }
        html += '<div class="stat-note">ρ near 1 means the methods rank image regions alike. Near 0 means they disagree.</div>';
        body.innerHTML = html;
    } catch (err) {
        body.innerText = 'Agreement unavailable: ' + err.message;
    }
}

document.addEventListener('DOMContentLoaded', () => {
    if (compareRoot()) runAll();
});
