/**
 * intro.js - Frontend interactions for DeepGuard Deepfake Detection System
 * Includes:
 * 1. File upload preview
 * 2. Multi-layer Heatmap Switcher
 * 3. Human Intervention Counterfactual Studio
 */

function showFileName() {
    const input = document.getElementById('imgfile');
    const display = document.getElementById('fileNameDisplay');
    if (input && input.files && input.files.length > 0) {
        display.innerText = input.files[0].name;
        display.style.display = 'block';
    } else if (display) {
        display.style.display = 'none';
    }
}

// -------------------------------------------------------------
// Heatmap Switcher Logic
// -------------------------------------------------------------
const HEATMAP_DESCRIPTIONS = {
    orig: "<strong>Original Input Image:</strong> Unprocessed source frame submitted for deepfake forensics analysis.",
    global: "<strong>Global Forensic Saliency:</strong> Token-level attention rollout from SigLIP's final transformer layer. Highlights hot zones that primarily steered the model's classification verdict.",
    boundary: "<strong>Facial Boundary & Blending Seams:</strong> Enforces spatial locality along the facial perimeter and jawline. Exposes edge discontinuities and Poisson blending artifacts.",
    eyes: "<strong>Orbital & Ocular Locality:</strong> Spatially bounded to ocular anatomy. Analyzes corneal specular highlights, iris boundary sharpness, and pupil consistency.",
    mouth: "<strong>Perioral & Dental Locality:</strong> Spatially bounded to oral anatomy. Checks for unnatural inter-dental blending, tooth morphing, and lip boundary distortions.",
    skin: "<strong>Dermal Micro-Texture Locality:</strong> Spatially bounded to cheeks and forehead. Checks for excessive GAN/diffusion texture smoothing and pore structure cancellation."
};

function switchHeatmap(layerName) {
    const dataEl = document.getElementById('xaiData');
    const imgEl = document.getElementById('activeHeatmapImg');
    const descEl = document.getElementById('heatmapDesc');
    const tabs = document.querySelectorAll('.tab-btn');

    if (!dataEl || !imgEl) return;

    let targetSrc = "";
    if (layerName === 'orig') {
        targetSrc = dataEl.getAttribute('data-orig');
    } else {
        targetSrc = dataEl.getAttribute('data-' + layerName);
    }

    if (targetSrc) {
        imgEl.style.opacity = '0.4';
        setTimeout(() => {
            imgEl.src = targetSrc;
            imgEl.style.opacity = '1.0';
        }, 120);
    }

    // Update active tab button
    tabs.forEach(btn => {
        if (btn.getAttribute('onclick') && btn.getAttribute('onclick').includes(layerName)) {
            btn.classList.add('active');
        } else {
            btn.classList.remove('active');
        }
    });

    // Update description text
    if (descEl && HEATMAP_DESCRIPTIONS[layerName]) {
        descEl.innerHTML = HEATMAP_DESCRIPTIONS[layerName];
    }
}

// -------------------------------------------------------------
// Human Intervention Studio (trained CBM task head)
// -------------------------------------------------------------
let interventionTimeout = null;
let interventionSeq = 0;   // responses older than the latest request (or a reset) are ignored

function formatConcept(v) {
    return Number(v).toFixed(1) + '%';
}

function updateIntervention(slider) {
    const conceptId = slider.getAttribute('data-concept');
    const valDisplay = document.getElementById('val_' + conceptId);
    if (valDisplay) {
        valDisplay.innerText = formatConcept(slider.value);
    }

    // Debounce API calls slightly for smooth UI
    clearTimeout(interventionTimeout);
    interventionTimeout = setTimeout(() => {
        sendInterventionRequest();
    }, 80);
}

function sendInterventionRequest() {
    const sliders = document.querySelectorAll('.concept-slider');
    const conceptValues = {};

    sliders.forEach(s => {
        const cid = s.getAttribute('data-concept');
        conceptValues[cid] = parseFloat(s.value);
    });

    const seq = ++interventionSeq;
    fetch('/intervene', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ concepts: conceptValues })
    })
    .then(res => res.json())
    .then(data => {
        if (seq !== interventionSeq) return;  // superseded by a newer request or a reset
        if (data.success) {
            updateCounterfactualUI(data.verdict, data.confidence);
        } else {
            console.error("Intervention API error:", data.error);
        }
    })
    .catch(err => {
        console.error("Intervention API error:", err);
    });
}

function updateCounterfactualUI(verdict, confidence) {
    const badge = document.getElementById('cfBadge');
    const verdictText = document.getElementById('cfVerdictText');
    const confText = document.getElementById('cfConfidenceText');

    if (!badge || !verdictText || !confText) return;

    verdictText.innerText = verdict;
    confText.innerText = confidence + '%';

    if (verdict === 'REAL') {
        badge.classList.remove('cf-fake');
        badge.classList.add('cf-real');
    } else {
        badge.classList.remove('cf-real');
        badge.classList.add('cf-fake');
    }
}

function resetIntervention() {
    const dataEl = document.getElementById('xaiData');
    if (!dataEl) return;

    // Cancel any pending or in-flight intervention so it cannot overwrite the reset.
    clearTimeout(interventionTimeout);
    interventionSeq++;

    const sliders = document.querySelectorAll('.concept-slider');
    sliders.forEach(s => {
        const cid = s.getAttribute('data-concept');
        const initVal = dataEl.getAttribute('data-init-' + cid);
        if (initVal !== null) {
            s.value = initVal;
            const valDisplay = document.getElementById('val_' + cid);
            if (valDisplay) {
                valDisplay.innerText = formatConcept(initVal);
            }
        }
    });

    // Restore the original CBM output exactly as computed for the predicted bottleneck.
    const v = dataEl.getAttribute('data-init-verdict');
    const c = dataEl.getAttribute('data-init-confidence');
    if (v && c) {
        updateCounterfactualUI(v, c);
    }
}

// Initialize on page load if dashboard is present
document.addEventListener('DOMContentLoaded', () => {
    const badge = document.getElementById('cfBadge');
    const verdictText = document.getElementById('cfVerdictText');
    if (badge && verdictText) {
        const v = verdictText.innerText.trim();
        if (v === 'REAL') {
            badge.classList.add('cf-real');
        } else if (v === 'FAKE') {
            badge.classList.add('cf-fake');
        }
    }
});
