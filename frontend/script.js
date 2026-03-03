/* ======================================================
   Insurance Fraud Detection — Client-side Logic
   ====================================================== */

const API_BASE = "http://localhost:8000/api";

// --- DOM Refs ---
const form            = document.getElementById("fraudForm");
const submitBtn       = document.getElementById("submitBtn");
const fillSampleBtn   = document.getElementById("fillSampleBtn");
const clearFormBtn    = document.getElementById("clearFormBtn");
const loadingOverlay  = document.getElementById("loadingOverlay");
const resultCard      = document.getElementById("resultCard");
const resultHeader    = document.getElementById("resultHeader");
const resultIcon      = document.getElementById("resultIcon");
const resultTitle     = document.getElementById("resultTitle");
const resultSubtitle  = document.getElementById("resultSubtitle");
const confidenceBar   = document.getElementById("confidenceBar");
const confidenceValue = document.getElementById("confidenceValue");
const detailModel     = document.getElementById("detailModel");
const detailFraudProb = document.getElementById("detailFraudProb");
const detailNotFraud  = document.getElementById("detailNotFraudProb");
const detailTime      = document.getElementById("detailTime");
const errorCard       = document.getElementById("errorCard");
const errorMessage    = document.getElementById("errorMessage");

// --- Sample Data ---
const SAMPLE_DATA = {
    age_of_driver:      35,
    safety_rating:      75,
    annual_income:      55000,
    high_education:     1,
    address_change:     0,
    past_num_of_claims: 1,
    witness_present:    1,
    liab_prct:          50,
    police_report:      1,
    age_of_vehicle:     5,
    vehicle_price:      28000,
    total_claim:        15000,
    injury_claim:       3000,
    policy_deductible:  1000,
    annual_premium:     1200,
    days_open:          8,
    form_defects:       2,
};

// All number input field names
const NUMBER_FIELDS = [
    "age_of_driver", "safety_rating", "annual_income",
    "past_num_of_claims", "liab_prct",
    "age_of_vehicle", "vehicle_price",
    "total_claim", "injury_claim",
    "policy_deductible", "annual_premium",
    "days_open", "form_defects",
];

// Toggle field names
const TOGGLE_FIELDS = ["high_education", "address_change", "witness_present", "police_report"];

// ============================================================
// Background Particles
// ============================================================
function initParticles() {
    const container = document.getElementById("bgParticles");
    const count = 30;
    for (let i = 0; i < count; i++) {
        const p = document.createElement("div");
        p.className = "particle";
        const size = Math.random() * 4 + 2;
        p.style.width  = size + "px";
        p.style.height = size + "px";
        p.style.left   = Math.random() * 100 + "%";
        p.style.bottom = "-10px";
        p.style.animationDuration = (Math.random() * 15 + 10) + "s";
        p.style.animationDelay    = (Math.random() * 10) + "s";
        container.appendChild(p);
    }
}

// ============================================================
// Toggle Buttons
// ============================================================
document.querySelectorAll(".toggle-btn").forEach(btn => {
    btn.addEventListener("click", () => {
        const current = btn.getAttribute("data-value");
        btn.setAttribute("data-value", current === "0" ? "1" : "0");
    });
});

// ============================================================
// Fill Sample Data
// ============================================================
fillSampleBtn.addEventListener("click", () => {
    // Number fields
    NUMBER_FIELDS.forEach(name => {
        const el = document.getElementById(name);
        if (el) el.value = SAMPLE_DATA[name];
    });
    // Toggle fields
    TOGGLE_FIELDS.forEach(name => {
        const el = document.getElementById(name);
        if (el) el.setAttribute("data-value", String(SAMPLE_DATA[name]));
    });
});

// ============================================================
// Clear Form
// ============================================================
clearFormBtn.addEventListener("click", () => {
    form.reset();
    TOGGLE_FIELDS.forEach(name => {
        const el = document.getElementById(name);
        if (el) el.setAttribute("data-value", "0");
    });
    hideResults();
});

// ============================================================
// Collect Form Data
// ============================================================
function collectFormData() {
    const data = {};

    NUMBER_FIELDS.forEach(name => {
        const el = document.getElementById(name);
        data[name] = parseFloat(el.value);
    });

    TOGGLE_FIELDS.forEach(name => {
        const el = document.getElementById(name);
        data[name] = parseInt(el.getAttribute("data-value"), 10);
    });

    return data;
}

// ============================================================
// Validate
// ============================================================
function validateFormData(data) {
    for (const key of NUMBER_FIELDS) {
        if (isNaN(data[key]) || data[key] === null || data[key] === undefined) {
            return `Please fill in the "${key.replace(/_/g, " ")}" field.`;
        }
    }
    if (data.injury_claim > data.total_claim) {
        return "Injury claim cannot exceed total claim amount.";
    }
    return null;
}

// ============================================================
// Submit → API
// ============================================================
form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const data = collectFormData();
    const err  = validateFormData(data);

    if (err) {
        showError(err);
        return;
    }

    hideResults();
    showLoading(true);

    try {
        const res = await fetch(`${API_BASE}/predict`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify(data),
        });

        if (!res.ok) {
            const body = await res.json().catch(() => null);
            throw new Error(body?.detail || `Server responded with ${res.status}`);
        }

        const json = await res.json();

        if (json.success === false) {
            throw new Error(json.message || "Prediction failed");
        }

        showResult(json.data || json);
    } catch (error) {
        showError(
            error.message.includes("Failed to fetch") || error.message.includes("NetworkError")
                ? "Cannot connect to the backend API. Make sure the server is running at " + API_BASE
                : error.message
        );
    } finally {
        showLoading(false);
    }
});

// ============================================================
// Show / Hide Helpers
// ============================================================
function showLoading(on) {
    loadingOverlay.classList.toggle("active", on);
    submitBtn.disabled = on;
}

function hideResults() {
    resultCard.classList.remove("visible");
    errorCard.classList.remove("visible");
}

function showError(msg) {
    hideResults();
    errorMessage.textContent = msg;
    errorCard.classList.add("visible");
    errorCard.scrollIntoView({ behavior: "smooth", block: "center" });
}

function showResult(data) {
    hideResults();

    const prediction = data.prediction ?? data.prediction_label;
    const isFraud    = data.prediction === 1 || data.prediction_label === "Fraud";
    const probFraud  = data.probabilities?.fraud;
    const probSafe   = data.probabilities?.not_fraud;
    const confidence = data.confidence;
    const confPct    = confidence != null ? (confidence * 100).toFixed(1) : null;

    // Determine risk level
    let riskLevel = "safe";
    if (isFraud) riskLevel = "fraud";
    else if (confidence != null && confidence < 0.7) riskLevel = "uncertain";

    // Header
    resultHeader.className = "result-header " + riskLevel;
    resultIcon.textContent = riskLevel === "fraud" ? "⚠" : riskLevel === "uncertain" ? "❓" : "✓";
    resultTitle.textContent =
        riskLevel === "fraud"  ? "Fraud Detected"
      : riskLevel === "uncertain" ? "Uncertain"
      : "Claim Looks Safe";
    resultSubtitle.textContent =
        riskLevel === "fraud"  ? "This claim has a high probability of being fraudulent."
      : riskLevel === "uncertain" ? "The model is not confident enough — manual review recommended."
      : "This claim appears legitimate.";

    // Confidence bar
    confidenceBar.className = "confidence-bar " + riskLevel;
    const barPct = confPct || (probFraud != null ? (Math.max(probFraud, probSafe) * 100).toFixed(1) : 0);
    setTimeout(() => { confidenceBar.style.width = barPct + "%"; }, 50);
    confidenceValue.textContent = barPct + "%";

    // Details
    detailModel.textContent      = data.model || "ML Model";
    detailFraudProb.textContent  = probFraud != null ? (probFraud * 100).toFixed(2) + "%" : "N/A";
    detailNotFraud.textContent   = probSafe  != null ? (probSafe  * 100).toFixed(2) + "%" : "N/A";
    detailTime.textContent       = data.processing_time_ms != null ? data.processing_time_ms.toFixed(1) + " ms" : "N/A";

    resultCard.classList.add("visible");
    resultCard.scrollIntoView({ behavior: "smooth", block: "center" });
}

// ============================================================
// Init
// ============================================================
initParticles();
