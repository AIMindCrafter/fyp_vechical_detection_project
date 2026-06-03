/**
 * VehicleVision AI — Dashboard Frontend Controller
 * Handles user interactions, API integration, and Chart.js analytics visualization.
 */

// ── DOM Elements ──
const els = {
    // Top Navbar Status Info
    modelStatus: document.getElementById('modelStatus'),
    modelTarget: document.getElementById('modelTarget'),
    
    // Viewport State Sections
    landingState: document.getElementById('landingState'),
    loadingSection: document.getElementById('loadingSection'),
    resultsSection: document.getElementById('resultsSection'),
    
    // Landing State Specific Elements
    uploadBox: document.getElementById('uploadBox'),
    fileInput: document.getElementById('fileInput'),
    previewSection: document.getElementById('previewSection'),
    previewImage: document.getElementById('previewImage'),
    btnRemoveImage: document.getElementById('btnRemoveImage'),
    classTagsGrid: document.getElementById('classTagsGrid'),
    confidenceSlider: document.getElementById('confidenceSlider'),
    confidenceValue: document.getElementById('confidenceValue'),
    iouSlider: document.getElementById('iouSlider'),
    iouValue: document.getElementById('iouValue'),
    btnDetect: document.getElementById('btnDetect'),
    
    // KPI Metrics in Results Section
    kpiTotal: document.getElementById('kpiTotal'),
    kpiLatency: document.getElementById('kpiLatency'),
    kpiAvgConfidence: document.getElementById('kpiAvgConfidence'),
    kpiDominant: document.getElementById('kpiDominant'),
    
    // Results Visuals
    originalResult: document.getElementById('originalResult'),
    detectedResult: document.getElementById('detectedResult'),
    
    // Table, Chart & Actions
    detTableBody: document.getElementById('detTableBody'),
    btnNewDetection: document.getElementById('btnNewDetection'),
    btnDownload: document.getElementById('btnDownload'),
    btnClearHistory: document.getElementById('btnClearHistory'),
    toastContainer: document.getElementById('toastContainer'),
};

// ── State variables ──
let selectedFile = null;
let lastResultImageUrl = null;
let chartInstance = null;
let allModelClasses = {};

// ── Harmonious Color Palette for Chart.js and badging ──
const PALETTE_COLORS = [
    '#2563eb', // Blue
    '#0ea5e9', // Sky
    '#10b981', // Emerald
    '#eab308', // Yellow
    '#f97316', // Orange
    '#ef4444', // Red
    '#a855f7', // Purple
    '#ec4899', // Pink
    '#14b8a6', // Teal
    '#6366f1', // Indigo
];

function getPaletteColor(index) {
    return PALETTE_COLORS[index % PALETTE_COLORS.length];
}

// ── Toast Notifications ──
function showToast(message, type = 'success') {
    const toast = document.createElement('div');
    toast.className = `toast toast--${type}`;
    const icon = type === 'success' ? '✅' : '❌';
    toast.innerHTML = `<span style="margin-right: 0.35rem">${icon}</span><span>${message}</span>`;
    els.toastContainer.appendChild(toast);
    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateY(10px)';
        setTimeout(() => toast.remove(), 400);
    }, 3000);
}

// ── Load Model Configuration ──
async function loadModelConfig() {
    try {
        const res = await fetch('/api/model-info');
        const data = await res.json();
        
        allModelClasses = data.classes || {};
        
        // Render class badges in landing state
        els.classTagsGrid.innerHTML = '';
        const classEntries = Object.entries(allModelClasses);
        
        if (classEntries.length > 0) {
            classEntries.forEach(([id, name]) => {
                const badge = document.createElement('span');
                badge.className = 'class-tag';
                badge.textContent = name;
                els.classTagsGrid.appendChild(badge);
            });
        } else {
            els.classTagsGrid.innerHTML = '<span class="class-tag">General Objects</span>';
        }

        // Update target metadata
        els.modelTarget.textContent = data.model_name || 'YOLOv8';
        
        // Set service to Active
        els.modelStatus.classList.add('active');
        els.modelStatus.querySelector('.status-dot').style.backgroundColor = '#16a34a';
        els.modelStatus.querySelector('.status-text').textContent = 'System Ready';
        
        showToast('YOLOv8 configuration loaded successfully');
    } catch (err) {
        console.error(err);
        els.modelStatus.querySelector('.status-text').textContent = 'Offline';
        showToast('Error connecting to detection engine', 'error');
    }
}

// ── Drag & Drop Event Listeners ──
els.uploadBox.addEventListener('click', () => els.fileInput.click());
els.uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    els.uploadBox.classList.add('drag-over');
});
els.uploadBox.addEventListener('dragleave', () => {
    els.uploadBox.classList.remove('drag-over');
});
els.uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    els.uploadBox.classList.remove('drag-over');
    if (e.dataTransfer.files.length > 0) {
        handleFileSelection(e.dataTransfer.files[0]);
    }
});
els.fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelection(e.target.files[0]);
    }
});

function handleFileSelection(file) {
    const validMimes = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp'];
    if (!validMimes.includes(file.type)) {
        showToast('Unsupported format. Please select JPEG, PNG, WebP, or BMP.', 'error');
        return;
    }
    
    selectedFile = file;
    
    // Switch state to show image preview and hide upload box
    const reader = new FileReader();
    reader.onload = (e) => {
        els.previewImage.src = e.target.result;
        
        els.uploadBox.style.display = 'none';
        els.previewSection.style.display = 'block';
        els.btnDetect.disabled = false;
        
        showToast('Frame loaded. Ready for inference.');
    };
    reader.readAsDataURL(file);
}

// ── Parameter Sliders ──
els.confidenceSlider.addEventListener('input', (e) => {
    els.confidenceValue.textContent = parseFloat(e.target.value).toFixed(2);
});

els.iouSlider.addEventListener('input', (e) => {
    els.iouValue.textContent = parseFloat(e.target.value).toFixed(2);
});

// ── Remove Loaded Image ──
els.btnRemoveImage.addEventListener('click', resetDashboardToEmpty);
els.btnNewDetection.addEventListener('click', () => {
    resetDashboardToEmpty();
    window.scrollTo({ top: 0, behavior: 'smooth' });
});

function resetDashboardToEmpty() {
    selectedFile = null;
    els.fileInput.value = '';
    
    els.uploadBox.style.display = 'block';
    els.previewSection.style.display = 'none';
    
    els.landingState.style.display = 'block';
    els.resultsSection.style.display = 'none';
    els.loadingSection.style.display = 'none';
    
    els.btnDetect.disabled = true;
}

// ── Execute Detection (API) ──
els.btnDetect.addEventListener('click', executeModelInference);

async function executeModelInference() {
    if (!selectedFile) return;

    // Show loading state
    els.landingState.style.display = 'none';
    els.resultsSection.style.display = 'none';
    els.loadingSection.style.display = 'block';
    els.btnDetect.disabled = true;

    const formData = new FormData();
    formData.append('file', selectedFile);
    
    const confidence = parseFloat(els.confidenceSlider.value);
    const iou = parseFloat(els.iouSlider.value);

    try {
        const res = await fetch(`/api/detect?confidence=${confidence}&iou=${iou}`, {
            method: 'POST',
            body: formData
        });
        
        if (!res.ok) {
            const errorData = await res.json();
            throw new Error(errorData.detail || 'Inference failure');
        }

        const data = await res.json();
        els.loadingSection.style.display = 'none';
        renderResultsDashboard(data);
    } catch (err) {
        console.error(err);
        els.loadingSection.style.display = 'none';
        els.landingState.style.display = 'block';
        els.btnDetect.disabled = false;
        showToast(err.message, 'error');
    }
}

// ── Render Dashboard Results ──
function renderResultsDashboard(data) {
    els.resultsSection.style.display = 'block';
    
    // Smooth scroll down to main dashboard contents
    els.resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

    // 1. Update KPI Values
    els.kpiTotal.textContent = data.total_detections;
    els.kpiLatency.textContent = `${data.inference_time_ms} ms`;
    
    // Average confidence computation
    let avgConf = 0;
    if (data.detections.length > 0) {
        const sum = data.detections.reduce((acc, curr) => acc + curr.confidence, 0);
        avgConf = Math.round((sum / data.detections.length) * 100);
    }
    els.kpiAvgConfidence.textContent = `${avgConf}%`;

    // Dominant class extraction
    let dominant = 'None';
    let maxCount = 0;
    Object.entries(data.class_summary).forEach(([name, count]) => {
        if (count > maxCount) {
            maxCount = count;
            dominant = name;
        }
    });
    els.kpiDominant.textContent = dominant.charAt(0).toUpperCase() + dominant.slice(1);

    // 2. Set result frames
    const cacheBuster = `?t=${Date.now()}`;
    els.originalResult.src = data.original_image + cacheBuster;
    els.detectedResult.src = data.result_image + cacheBuster;
    lastResultImageUrl = data.result_image;

    // 3. Build Detections Registry Table
    els.detTableBody.innerHTML = '';
    if (data.detections.length > 0) {
        data.detections.forEach((det, idx) => {
            const color = getPaletteColor(det.class_id);
            const confPercent = Math.round(det.confidence * 100);
            const tr = document.createElement('tr');
            
            tr.innerHTML = `
                <td style="font-family:var(--font-mono);color:var(--text-muted)">#${idx + 1}</td>
                <td>
                    <span class="class-badge" style="background-color:${color}15;color:${color}">
                        <span class="class-badge__dot" style="background-color:${color}"></span>
                        ${det.class_name}
                    </span>
                </td>
                <td>
                    <div class="conf-bar">
                        <div class="conf-bar__track">
                            <div class="conf-bar__fill" style="width:${confPercent}%;background-color:${color}"></div>
                        </div>
                        <span class="conf-bar__value" style="color:${color}">${confPercent}%</span>
                    </div>
                </td>
                <td class="bbox-text">[${det.bbox.x1}, ${det.bbox.y1}, ${det.bbox.x2}, ${det.bbox.y2}]</td>
            `;
            els.detTableBody.appendChild(tr);
        });
    } else {
        els.detTableBody.innerHTML = `
            <tr>
                <td colspan="4" style="text-align:center;color:var(--text-muted);padding:3rem;">
                    No elements detected. Adjust model parameters and re-execute.
                </td>
            </tr>
        `;
    }

    // 4. Draw Distribution Chart using Chart.js
    renderDistributionChart(data.class_summary);
    
    // Enable run buttons
    els.btnDetect.disabled = false;
}

// ── Render Chart.js Distribution ──
function renderDistributionChart(classSummary) {
    const labels = Object.keys(classSummary);
    const datasetValues = Object.values(classSummary);
    
    const colors = labels.map((_, i) => getPaletteColor(i));

    if (chartInstance) {
        chartInstance.destroy();
    }

    const ctx = document.getElementById('classesChart').getContext('2d');
    
    if (labels.length === 0) {
        ctx.clearRect(0, 0, 400, 400);
        ctx.fillStyle = '#64748b';
        ctx.textAlign = 'center';
        ctx.font = '14px Plus Jakarta Sans';
        ctx.fillText('No distribution data available', 200, 140);
        return;
    }

    chartInstance = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels.map(l => l.charAt(0).toUpperCase() + l.slice(1)),
            datasets: [{
                data: datasetValues,
                backgroundColor: colors,
                borderWidth: 2,
                borderColor: '#ffffff',
                hoverOffset: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        boxWidth: 12,
                        padding: 15,
                        font: {
                            family: 'Plus Jakarta Sans',
                            size: 11,
                            weight: '600'
                        },
                        color: '#475569'
                    }
                }
            },
            cutout: '65%'
        }
    });
}

// ── Export Annotated Frame ──
els.btnDownload.addEventListener('click', () => {
    if (!lastResultImageUrl) return;
    const link = document.createElement('a');
    link.href = lastResultImageUrl;
    link.download = `detection_analytics_${Date.now()}.jpg`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    showToast('Exporting annotated output');
});

// ── Reset/Clear History ──
els.btnClearHistory.addEventListener('click', async () => {
    try {
        await fetch('/api/clear-history', { method: 'DELETE' });
        showToast('All results and system caches cleared');
        resetDashboardToEmpty();
    } catch (err) {
        showToast('Error resetting database caches', 'error');
    }
});

// Initialize on page load
document.addEventListener('DOMContentLoaded', loadModelConfig);
