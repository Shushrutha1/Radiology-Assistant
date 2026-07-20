/**
 * RadAI API Client for communicating with FastAPI Backend Endpoints
 */
const API_BASE_URL = window.location.origin;

class RadAIClient {
    constructor() {
        this.baseUrl = API_BASE_URL;
    }

    async validateImage(file) {
        const formData = new FormData();
        formData.append("file", file);

        const response = await fetch(`${this.baseUrl}/api/v1/upload`, {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || "Image validation failed.");
        }
        return await response.json();
    }

    async runWorkflow(file, patientId) {
        const formData = new FormData();
        formData.append("file", file);
        if (patientId) {
            formData.append("patient_id", patientId);
        }

        const response = await fetch(`${this.baseUrl}/api/v1/predict`, {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(typeof err.detail === "object" ? err.detail.message : err.detail);
        }
        return await response.json();
    }

    async sendChatMessage(question, sessionId, patientId = null, reportId = null) {
        const payload = {
            question: question,
            session_id: sessionId,
            patient_id: patientId,
            report_id: reportId
        };

        const response = await fetch(`${this.baseUrl}/api/v1/chat`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            throw new Error("Failed to send chat message.");
        }
        return await response.json();
    }

    async getScanHistory() {
        const response = await fetch(`${this.baseUrl}/api/v1/history`);
        if (!response.ok) {
            throw new Error("Failed to fetch scan history.");
        }
        return await response.json();
    }

    async getAdminStats() {
        const response = await fetch(`${this.baseUrl}/api/v1/admin/stats`);
        if (!response.ok) {
            throw new Error("Failed to fetch admin stats.");
        }
        return await response.json();
    }

    async getMedicalDocuments() {
        const response = await fetch(`${this.baseUrl}/api/v1/admin/documents`);
        if (!response.ok) {
            throw new Error("Failed to fetch medical documents.");
        }
        return await response.json();
    }
}

const api = new RadAIClient();
