/**
 * ChurnSense AI — Frontend Logic
 * Handles form submission, ML prediction, GenAI intake, retention strategy, and what-if copilot.
 */

const API_BASE = "http://127.0.0.1:5000";

// ─── DOM Elements ───────────────────────────────────────────
const predictForm = document.getElementById("predict-form");
const predictBtn = document.getElementById("predict-btn");
const btnText = predictBtn.querySelector(".btn-text");
const btnLoader = predictBtn.querySelector(".btn-loader");
const resultCard = document.getElementById("result-card");
const closeResult = document.getElementById("close-result");
const modelAccuracy = document.getElementById("model-accuracy");
const genaiStatusEl = document.getElementById("genai-status");

// GenAI Intake Elements
const aiCustomerNotes = document.getElementById("ai-customer-notes");
const aiParseBtn = document.getElementById("ai-parse-btn");
const fillExampleBtn = document.getElementById("fill-example-btn");
const aiParseFeedback = document.getElementById("ai-parse-feedback");

// GenAI Retention Plan Elements
const genaiLoading = document.getElementById("genai-loading");
const genaiContent = document.getElementById("genai-content");
const genaiPlanMode = document.getElementById("genai-plan-mode");
const genaiNotice = document.getElementById("genai-notice");
const aiSummary = document.getElementById("ai-summary");
const aiDriversList = document.getElementById("ai-drivers-list");
const aiActionsList = document.getElementById("ai-actions-list");
const aiEmailSubject = document.getElementById("ai-email-subject");
const aiEmailBody = document.getElementById("ai-email-body");
const aiScriptList = document.getElementById("ai-script-list");
const copyEmailBtn = document.getElementById("copy-email-btn");

// Copilot Elements
const copilotMessages = document.getElementById("copilot-messages");
const copilotInput = document.getElementById("copilot-input");
const copilotSendBtn = document.getElementById("copilot-send-btn");

let lastCustomerPayload = null;
let lastPredictionData = null;

// ─── Load Model & GenAI Info ────────────────────────────────
async function loadModelInfo() {
    try {
        const res = await fetch(`${API_BASE}/model-info`);
        const data = await res.json();
        modelAccuracy.textContent = `Model Accuracy: ${(data.test_accuracy * 100).toFixed(1)}%`;

        if (data.genai) {
            genaiStatusEl.textContent = data.genai.configured
                ? `GenAI: ${data.genai.provider} (${data.genai.model})`
                : "GenAI: Grounded Playbook Mode";
        }
    } catch (err) {
        modelAccuracy.textContent = "Model: Ready";
        genaiStatusEl.textContent = "GenAI: Offline";
    }
}

loadModelInfo();

// ─── Collect Form Payload ───────────────────────────────────
function collectFormPayload() {
    const formData = new FormData(predictForm);
    const payload = {};

    for (const [key, value] of formData.entries()) {
        if (["tenure", "SeniorCitizen"].includes(key)) {
            payload[key] = parseInt(value, 10);
        } else if (["MonthlyCharges", "TotalCharges"].includes(key)) {
            payload[key] = parseFloat(value);
        } else {
            payload[key] = value;
        }
    }
    return payload;
}

function applyCustomerToForm(customer) {
    Object.entries(customer).forEach(([key, value]) => {
        const field = predictForm.elements.namedItem(key);
        if (field) {
            field.value = String(value);
        }
    });
}

// ─── AI Smart Intake ────────────────────────────────────────
fillExampleBtn.addEventListener("click", () => {
    aiCustomerNotes.value =
        "Female senior citizen, 2 months tenure on Fiber optic internet, $94.50 monthly charges, Month-to-month contract paying by Electronic check, no online security and no tech support.";
});

aiParseBtn.addEventListener("click", async () => {
    const description = aiCustomerNotes.value.trim();
    if (!description) {
        aiParseFeedback.textContent = "Please enter a short description of the customer first.";
        aiParseFeedback.classList.remove("hidden");
        return;
    }

    aiParseBtn.disabled = true;
    aiParseBtn.textContent = "Parsing...";
    aiParseFeedback.classList.add("hidden");

    try {
        const res = await fetch(`${API_BASE}/ai/parse-customer`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ description }),
        });
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || "Failed to parse customer notes");
        }

        applyCustomerToForm(data.customer);
        const count = (data.extracted_fields || []).length;
        aiParseFeedback.textContent = `Auto-filled form (${count} matched fields via ${data.provider}: ${data.model}). Review and click Predict Churn Risk.`;
        aiParseFeedback.classList.remove("hidden");
    } catch (err) {
        aiParseFeedback.textContent = `Error: ${err.message}. Make sure the Flask server is running on port 5000.`;
        aiParseFeedback.classList.remove("hidden");
    } finally {
        aiParseBtn.disabled = false;
        aiParseBtn.textContent = "✨ Auto-Fill Form";
    }
});

// ─── Form Submit ────────────────────────────────────────────
predictForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = collectFormPayload();

    btnText.style.display = "none";
    btnLoader.style.display = "inline-flex";
    predictBtn.disabled = true;

    try {
        const res = await fetch(`${API_BASE}/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });

        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        lastCustomerPayload = payload;
        lastPredictionData = data;

        showResult(data);
        loadRetentionPlan(payload, data);
    } catch (err) {
        alert("Error: " + err.message + "\n\nMake sure the Flask server is running on port 5000.");
    } finally {
        btnText.style.display = "inline";
        btnLoader.style.display = "none";
        predictBtn.disabled = false;
    }
});

// ─── Show ML Prediction Result ──────────────────────────────
function showResult(data) {
    resultCard.classList.remove("hidden");

    setTimeout(() => {
        resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 100);

    const churnProb = data.probability.churn;
    const noChurnProb = data.probability.no_churn;
    const isChurn = data.churn;

    const predLabel = document.getElementById("prediction-label");
    const predIcon = document.getElementById("pred-icon");
    const predText = document.getElementById("pred-text");

    predLabel.className = "prediction-label " + (isChurn ? "risk" : "safe");
    predIcon.textContent = isChurn ? "⚠️" : "✅";
    predText.textContent = isChurn ? "High Churn Risk" : "Customer is Safe";

    const gaugeFill = document.getElementById("gauge-fill");
    const gaugeValue = document.getElementById("gauge-value");

    const totalArc = 251.33;
    const targetOffset = totalArc * (1 - churnProb);

    if (isChurn) {
        gaugeFill.setAttribute("stroke", "url(#gaugeGradRed)");
        gaugeValue.style.color = "var(--red)";
    } else {
        gaugeFill.setAttribute("stroke", "url(#gaugeGradGreen)");
        gaugeValue.style.color = "var(--green)";
    }

    gaugeFill.style.strokeDashoffset = totalArc;
    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            gaugeFill.style.strokeDashoffset = targetOffset;
        });
    });

    animateCounter(gaugeValue, 0, Math.round(churnProb * 100), 1200, "%");

    const probBarSafe = document.getElementById("prob-bar-safe");
    const probBarRisk = document.getElementById("prob-bar-risk");
    const probSafe = document.getElementById("prob-safe");
    const probRisk = document.getElementById("prob-risk");

    probBarSafe.style.width = "0%";
    probBarRisk.style.width = "0%";

    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            probBarSafe.style.width = `${noChurnProb * 100}%`;
            probBarRisk.style.width = `${churnProb * 100}%`;
        });
    });

    probSafe.textContent = `${(noChurnProb * 100).toFixed(1)}%`;
    probRisk.textContent = `${(churnProb * 100).toFixed(1)}%`;
    document.getElementById("confidence-val").textContent = `${data.confidence}%`;

    // Reset copilot thread for the new customer
    copilotMessages.replaceChildren();
}

// ─── Load GenAI Retention Plan ──────────────────────────────
async function loadRetentionPlan(customer, prediction) {
    genaiLoading.classList.remove("hidden");
    genaiContent.classList.add("hidden");
    genaiPlanMode.textContent = "Generating...";

    try {
        const res = await fetch(`${API_BASE}/ai/retention-plan`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ customer, prediction }),
        });
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || "Failed to generate retention plan");
        }

        renderRetentionPlan(data.plan);
    } catch (err) {
        genaiPlanMode.textContent = "Unavailable";
        genaiNotice.textContent = `Could not generate GenAI retention plan: ${err.message}`;
        genaiNotice.classList.remove("hidden");
        genaiContent.classList.remove("hidden");
    } finally {
        genaiLoading.classList.add("hidden");
    }
}

function renderRetentionPlan(plan) {
    genaiPlanMode.textContent = `${plan.provider} (${plan.model})`;

    if (plan.notice || plan.fallback_reason) {
        genaiNotice.textContent = plan.fallback_reason || plan.notice;
        genaiNotice.classList.remove("hidden");
    } else {
        genaiNotice.classList.add("hidden");
    }

    aiSummary.textContent = plan.summary || "";

    // Drivers list
    aiDriversList.replaceChildren();
    (plan.key_drivers || []).forEach((driver) => {
        const li = document.createElement("li");
        li.textContent = driver;
        aiDriversList.appendChild(li);
    });

    // Actions list
    aiActionsList.replaceChildren();
    (plan.recommended_actions || []).forEach((action) => {
        const card = document.createElement("div");
        card.className = "ai-action-item";

        const top = document.createElement("div");
        top.className = "ai-action-top";

        const title = document.createElement("span");
        title.textContent = action.title || "Retention Action";

        const impact = document.createElement("span");
        impact.className = "ai-impact-pill";
        impact.textContent = `${action.impact || "Medium"} Impact`;

        top.appendChild(title);
        top.appendChild(impact);

        const rationale = document.createElement("div");
        rationale.className = "ai-action-rationale";
        rationale.textContent = action.rationale || "";

        card.appendChild(top);
        card.appendChild(rationale);
        aiActionsList.appendChild(card);
    });

    // Email draft
    const email = plan.outreach_email || {};
    aiEmailSubject.textContent = `Subject: ${email.subject || ""}`;
    aiEmailBody.textContent = email.body || "";

    // Call script
    aiScriptList.replaceChildren();
    (plan.call_script || []).forEach((step) => {
        const li = document.createElement("li");
        li.textContent = step;
        aiScriptList.appendChild(li);
    });

    genaiContent.classList.remove("hidden");
}

copyEmailBtn.addEventListener("click", async () => {
    const text = `${aiEmailSubject.textContent}\n\n${aiEmailBody.textContent}`;
    try {
        await navigator.clipboard.writeText(text);
        copyEmailBtn.textContent = "Copied!";
        setTimeout(() => {
            copyEmailBtn.textContent = "Copy Email";
        }, 1500);
    } catch {
        copyEmailBtn.textContent = "Copy failed";
    }
});

// ─── What-If Retention Copilot ──────────────────────────────
async function askCopilot(questionText) {
    if (!lastCustomerPayload || !lastPredictionData) return;
    const question = questionText.trim();
    if (!question) return;

    appendCopilotMessage("user", question);
    copilotInput.value = "";
    copilotSendBtn.disabled = true;
    copilotSendBtn.textContent = "Thinking...";

    try {
        const res = await fetch(`${API_BASE}/ai/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                question,
                customer: lastCustomerPayload,
                prediction: lastPredictionData,
            }),
        });
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || "Copilot request failed");
        }

        appendCopilotMessage("assistant", data.answer, data.simulation);
    } catch (err) {
        appendCopilotMessage("assistant", `Error: ${err.message}`);
    } finally {
        copilotSendBtn.disabled = false;
        copilotSendBtn.textContent = "Ask AI";
    }
}

function appendCopilotMessage(role, text, simulation = null) {
    const wrapper = document.createElement("div");
    wrapper.className = `copilot-msg ${role}`;

    if (simulation) {
        const badge = document.createElement("div");
        badge.className = "copilot-sim-badge";
        badge.textContent = `ML Simulation: ${simulation.original_churn_pct}% → ${simulation.new_churn_pct}% (${simulation.delta_pct >= 0 ? "+" : ""}${simulation.delta_pct}%)`;
        wrapper.appendChild(badge);
    }

    const body = document.createElement("div");
    body.textContent = text;
    wrapper.appendChild(body);

    copilotMessages.appendChild(wrapper);
    copilotMessages.scrollTop = copilotMessages.scrollHeight;
}

copilotSendBtn.addEventListener("click", () => askCopilot(copilotInput.value));
copilotInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
        e.preventDefault();
        askCopilot(copilotInput.value);
    }
});

document.querySelectorAll(".copilot-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
        askCopilot(chip.dataset.q || chip.textContent);
    });
});

// ─── Animate Counter ────────────────────────────────────────
function animateCounter(element, from, to, duration, suffix = "") {
    const startTime = performance.now();

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);

        const eased = 1 - Math.pow(1 - progress, 3);
        const current = Math.round(from + (to - from) * eased);

        element.textContent = current + suffix;

        if (progress < 1) {
            requestAnimationFrame(update);
        }
    }

    requestAnimationFrame(update);
}

// ─── Close Result ───────────────────────────────────────────
closeResult.addEventListener("click", () => {
    resultCard.classList.add("hidden");
});
