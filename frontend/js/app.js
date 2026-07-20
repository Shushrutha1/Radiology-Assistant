/**
 * Main Application Controller for Agentic AI Radiology Assistant UI
 */

let selectedFile = null;
let currentReportData = null;
let chatSessionId = "sess_" + Math.floor(Math.random() * 899999 + 100000);

document.addEventListener("DOMContentLoaded", () => {
    initNavigation();
    initDropzone();
    initThemeToggle();
    document.getElementById("chat-session-tag").innerText = `Session: ${chatSessionId}`;
});

/* --- NAVIGATION & VIEW CONTROLLER --- */
function switchView(viewName) {
    const panels = document.querySelectorAll(".view-panel");
    const navItems = document.querySelectorAll(".nav-item");

    panels.forEach(panel => panel.classList.remove("active"));
    navItems.forEach(item => item.classList.remove("active"));

    const targetPanel = document.getElementById(`view-${viewName}`);
    const targetNavItem = document.querySelector(`.nav-item[data-view="${viewName}"]`);

    if (targetPanel) targetPanel.classList.add("active");
    if (targetNavItem) targetNavItem.classList.add("active");

    // Update titles
    const titles = {
        "home": ["Home Overview", "Agentic AI-Powered Radiology Decision Support System"],
        "upload": ["Upload Chest X-Ray", "Agent 2 Automated Quality & Format Validation"],
        "prediction": ["AI Prediction & Grad-CAM", "Deep Neural Network Multi-Label Classification"],
        "report": ["Clinical Radiology Report", "Llama 3 & RAG Grounded Diagnostic Report"],
        "chat": ["Patient AI Chat Assistant", "Interactive Medical Q&A Grounded in Report Evidence"],
        "history": ["Radiology Audit History", "Complete Log of Previous Scans and Predictions"],
        "admin": ["Admin System Analytics", "Database Metrics, RAG Knowledge & Model Performance"]
    };

    if (titles[viewName]) {
        document.getElementById("current-view-title").innerText = titles[viewName][0];
        document.getElementById("current-view-subtitle").innerText = titles[viewName][1];
    }

    if (viewName === "history") loadScanHistory();
    if (viewName === "admin") loadAdminDashboard();
}

function initNavigation() {
    const navItems = document.querySelectorAll(".nav-item");
    navItems.forEach(item => {
        item.addEventListener("click", () => {
            if (!item.disabled) {
                switchView(item.getAttribute("data-view"));
            }
        });
    });
}

/* --- THEME TOGGLE --- */
function initThemeToggle() {
    const btn = document.getElementById("theme-toggle");
    btn.addEventListener("click", () => {
        document.documentElement.classList.toggle("light");
        const icon = btn.querySelector("i");
        if (document.documentElement.classList.contains("light")) {
            icon.className = "fa-solid fa-sun";
        } else {
            icon.className = "fa-solid fa-moon";
        }
    });
}

/* --- DROPZONE & FILE HANDLING --- */
function initDropzone() {
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("file-input");

    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
    });

    dropzone.addEventListener("dragleave", () => {
        dropzone.classList.remove("dragover");
    });

    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            handleFileSelect(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });
}

async function handleFileSelect(file) {
    selectedFile = file;

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById("preview-img").src = e.target.result;
        document.getElementById("preview-filename").innerText = file.name;
        document.getElementById("preview-filesize").innerText = (file.size / (1024 * 1024)).toFixed(2) + " MB";
        document.getElementById("file-preview-container").classList.remove("hidden");
    };
    reader.readAsDataURL(file);

    // Trigger Agent 2 Quality Validation
    const valCard = document.getElementById("validation-card");
    const valBadge = document.getElementById("val-badge");
    const issuesList = document.getElementById("val-issues-list");
    const metricsGrid = document.getElementById("val-metrics-grid");
    const btnRun = document.getElementById("btn-run-analysis");

    valCard.classList.remove("hidden");
    valBadge.className = "badge";
    valBadge.innerText = "Validating...";
    issuesList.innerHTML = "";
    metricsGrid.innerHTML = "";

    try {
        const valRes = await api.validateImage(file);
        
        if (valRes.status === "PASSED") {
            valBadge.className = "badge badge-success";
            valBadge.innerText = "PASSED";
            btnRun.disabled = false;
        } else if (valRes.status === "WARNING") {
            valBadge.className = "badge badge-warning";
            valBadge.innerText = "WARNING";
            btnRun.disabled = false;
        } else {
            valBadge.className = "badge badge-danger";
            valBadge.innerText = "FAILED";
            btnRun.disabled = true;
        }

        if (valRes.issues && valRes.issues.length > 0) {
            issuesList.innerHTML = valRes.issues.map(iss => `<li><i class="fa-solid fa-circle-exclamation"></i> ${iss}</li>`).join("");
        } else {
            issuesList.innerHTML = `<li><i class="fa-solid fa-circle-check"></i> Image quality meets all radiological standards.</li>`;
        }

        const m = valRes.metrics || {};
        metricsGrid.innerHTML = `
            <div class="metric-item"><strong>Resolution:</strong> ${m.resolution || 'N/A'}</div>
            <div class="metric-item"><strong>Blur Score:</strong> ${m.blur_variance || 'N/A'}</div>
            <div class="metric-item"><strong>Aspect Ratio:</strong> ${m.aspect_ratio || 'N/A'}</div>
        `;
    } catch (err) {
        valBadge.className = "badge badge-danger";
        valBadge.innerText = "ERROR";
        issuesList.innerHTML = `<li>${err.message}</li>`;
        btnRun.disabled = true;
    }
}

/* --- TRIGGER AGENTIC WORKFLOW --- */
async function triggerAgenticWorkflow() {
    if (!selectedFile) return;

    const patientId = document.getElementById("patient-id-input").value.trim() || "PAT-1008";
    const btnRun = document.getElementById("btn-run-analysis");
    btnRun.disabled = true;
    btnRun.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Running 6-Agent AI Diagnostic Workflow...`;

    try {
        const res = await api.runWorkflow(selectedFile, patientId);
        
        if (res.success && res.report) {
            currentReportData = res.report;
            renderPredictionResults(res.report);
            renderRadiologyReport(res.report);

            // Enable Nav buttons
            document.getElementById("nav-prediction").disabled = false;
            document.getElementById("nav-report").disabled = false;

            switchView("prediction");
        }
    } catch (err) {
        alert("Workflow Error: " + err.message);
    } finally {
        btnRun.disabled = false;
        btnRun.innerHTML = `<i class="fa-solid fa-microscope"></i> Run 6-Agent AI Diagnostic Workflow`;
    }
}

/* --- RENDER PREDICTION RESULTS --- */
function renderPredictionResults(report) {
    document.getElementById("res-patient-id").innerText = report.patient_id;
    document.getElementById("res-predicted-disease").innerText = report.predicted_disease;
    document.getElementById("res-confidence-percentage").innerText = report.confidence_percentage;

    // Display images
    const displayImg = document.getElementById("display-xray-img");
    displayImg.src = report.gradcam_url || report.image_url;

    // Render Multi-label Probability Bars
    const container = document.getElementById("prob-bars-container");
    container.innerHTML = "";

    const probs = report.all_probabilities || {};
    const sortedDiseases = Object.keys(probs).sort((a, b) => probs[b] - probs[a]);

    sortedDiseases.forEach(disease => {
        const score = probs[disease];
        const pct = (score * 100).toFixed(1);
        const isTop = disease === report.predicted_disease;

        const item = document.createElement("div");
        item.className = "prob-item";
        item.innerHTML = `
            <div class="prob-label">
                <span style="${isTop ? 'font-weight:700; color:var(--accent-cyan)' : ''}">${disease}</span>
                <span>${pct}%</span>
            </div>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width: ${pct}%; ${isTop ? 'background: var(--gradient-primary)' : 'background: var(--accent-indigo)'}"></div>
            </div>
        `;
        container.appendChild(item);
    });
}

function toggleVisualMode(mode) {
    if (!currentReportData) return;
    const btnGrad = document.getElementById("btn-show-gradcam");
    const btnOrig = document.getElementById("btn-show-original");
    const displayImg = document.getElementById("display-xray-img");

    if (mode === "gradcam") {
        btnGrad.classList.add("active");
        btnOrig.classList.remove("active");
        displayImg.src = currentReportData.gradcam_url || currentReportData.image_url;
    } else {
        btnOrig.classList.add("active");
        btnGrad.classList.remove("active");
        displayImg.src = currentReportData.image_url || currentReportData.gradcam_url;
    }
}

/* --- RENDER RADIOLOGY REPORT --- */
function renderRadiologyReport(report) {
    document.getElementById("rep-date").innerText = report.created_at || new Date().toISOString().split('T')[0];
    document.getElementById("rep-patient-id").innerText = report.patient_id;
    document.getElementById("rep-report-id").innerText = report.report_id || "REP-EXPERT";

    document.getElementById("rep-findings").innerText = report.findings;
    document.getElementById("rep-summary").innerText = report.clinical_summary;
    document.getElementById("rep-treatment").innerText = report.treatment_overview;
    document.getElementById("rep-precautions").innerText = report.precautions;
    document.getElementById("rep-disclaimer").innerText = report.disclaimer;

    const refList = document.getElementById("rep-references-list");
    refList.innerHTML = "";
    (report.medical_references || []).forEach(ref => {
        const li = document.createElement("li");
        li.innerText = ref;
        refList.appendChild(li);
    });
}

/* --- PATIENT CHAT ASSISTANT --- */
async function sendChatMessage() {
    const input = document.getElementById("chat-input");
    const question = input.value.trim();
    if (!question) return;

    input.value = "";
    appendChatMessage("user", question);

    const btn = document.getElementById("btn-send-chat");
    btn.disabled = true;

    try {
        const reportId = currentReportData ? currentReportData.report_id : null;
        const patientId = currentReportData ? currentReportData.patient_id : null;

        const res = await api.sendChatMessage(question, chatSessionId, patientId, reportId);
        appendChatMessage("bot", res.answer, res.sources);
    } catch (err) {
        appendChatMessage("bot", "Sorry, I encountered an issue processing your question. Please try again.");
    } finally {
        btn.disabled = false;
    }
}

function handleChatKeyPress(e) {
    if (e.key === "Enter") {
        sendChatMessage();
    }
}

function appendChatMessage(sender, text, sources = []) {
    const container = document.getElementById("chat-messages-container");
    const div = document.createElement("div");
    div.className = `message-bubble ${sender}`;

    let sourcesHtml = "";
    if (sources && sources.length > 0) {
        sourcesHtml = `<div style="font-size:11px; margin-top:8px; opacity:0.8;"><strong>Sources:</strong> ${sources.join(', ')}</div>`;
    }

    div.innerHTML = `
        <div class="bubble-header"><i class="fa-solid ${sender === 'user' ? 'fa-user' : 'fa-robot'}"></i> ${sender === 'user' ? 'You' : 'Radiology AI Assistant'}</div>
        <div class="bubble-body">${text} ${sourcesHtml}</div>
    `;

    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
}

/* --- SCAN HISTORY & ADMIN --- */
async function loadScanHistory() {
    const tbody = document.getElementById("history-tbody");
    tbody.innerHTML = `<tr><td colspan="6">Loading scan history...</td></tr>`;

    try {
        const data = await api.getScanHistory();
        if (data.length === 0) {
            tbody.innerHTML = `<tr><td colspan="6">No previous scans found in database.</td></tr>`;
            return;
        }

        tbody.innerHTML = data.map(item => `
            <tr>
                <td>${item.created_at}</td>
                <td><strong>${item.patient_id}</strong></td>
                <td><span style="color:var(--accent-cyan); font-weight:600;">${item.predicted_disease}</span></td>
                <td>${item.confidence_percentage}</td>
                <td><span class="badge ${item.image_quality_status === 'PASSED' ? 'badge-success' : 'badge-warning'}">${item.image_quality_status}</span></td>
                <td><button class="btn btn-secondary" style="padding:4px 10px; font-size:11px;" onclick="switchView('report')">View Report</button></td>
            </tr>
        `).join("");
    } catch (err) {
        tbody.innerHTML = `<tr><td colspan="6" style="color:var(--accent-rose)">Failed to load history.</td></tr>`;
    }
}

async function loadAdminDashboard() {
    try {
        const stats = await api.getAdminStats();
        document.getElementById("stat-total-scans").innerText = stats.total_predictions || 0;
        document.getElementById("stat-total-reports").innerText = stats.total_reports || 0;
        document.getElementById("stat-total-docs").innerText = stats.total_documents || 19;

        const docs = await api.getMedicalDocuments();
        const tbody = document.getElementById("admin-docs-tbody");
        tbody.innerHTML = docs.map(d => `
            <tr>
                <td><strong>${d.disease_name}</strong></td>
                <td><span class="badge badge-success">${d.category}</span></td>
                <td>${d.title}</td>
                <td>${d.source_reference}</td>
            </tr>
        `).join("");
    } catch (err) {
        console.error("Admin load error:", err);
    }
}
