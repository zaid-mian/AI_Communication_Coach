// ===== GLOBAL VARIABLES =====
let socket = null;
let currentPage = 'landing';
let mediaStream = null;
let mediaRecorder = null;
let recordedChunks = [];
let sessionTimer = null;
let sessionStartTime = null;
let currentJobId = null;
let jobCheckInterval = null;
let isRecording = false;
let charts = {};


// ===== DOM ELEMENTS =====
const elements = {
    pages: {
        landing: document.getElementById('landing'),
        upload: document.getElementById('upload'),
        realtime: document.getElementById('realtime'),
        processing: document.getElementById('processing'),
        results: document.getElementById('results'),
        error: document.getElementById('error')
    },
    navLinks: document.querySelectorAll('.nav-link'),
    modeCards: document.querySelectorAll('.mode-card'),
    // Upload section
    uploadArea: document.getElementById('upload-area'),
    fileInput: document.getElementById('file-input'),
    browseBtn: document.getElementById('browse-btn'),
    fileInfo: document.getElementById('file-info'),
    fileName: document.getElementById('file-name'),
    fileSize: document.getElementById('file-size'),
    removeFile: document.getElementById('remove-file'),
    uploadBtn: document.getElementById('upload-btn'),
    asyncMode: document.getElementById('async-mode'),
    // Real-time section
    localVideo: document.getElementById('localVideo'),
    startBtn: document.getElementById('startBtn'),
    stopBtn: document.getElementById('stopBtn'),
    statusIndicator: document.getElementById('statusIndicator'),
    statusText: document.getElementById('statusText'),
    permissionRequest: document.getElementById('permissionRequest'),
    errorContainer: document.getElementById('errorContainer'),
    // Metrics
    eyeContactValue: document.getElementById('eyeContactValue'),
    postureValue: document.getElementById('postureValue'),
    gesturesValue: document.getElementById('gesturesValue'),
    wpmValue: document.getElementById('wpmValue'),
    fillersValue: document.getElementById('fillersValue'),
    wordsValue: document.getElementById('wordsValue'),
    suggestionsList: document.getElementById('suggestionsList'),
    transcriptText: document.getElementById('transcriptText'),
    sessionSummary: document.getElementById('sessionSummary'),
    summaryContent: document.getElementById('summaryContent'),
    downloadRealtimeReport: document.getElementById('downloadRealtimeReport'),
    // Processing section
    progressPercentage: document.getElementById('progress-percentage'),
    progressStatus: document.getElementById('progress-status'),
    cancelBtn: document.getElementById('cancel-btn'),
    // Results section
    overallScore: document.getElementById('overall-score'),
    wpmScore: document.getElementById('wpm-score'),
    fillerScore: document.getElementById('filler-score'),
    eyeContactScore: document.getElementById('eye-contact-score'),
    sentimentScore: document.getElementById('sentiment-score'),
    speechMetrics: document.getElementById('speech-metrics'),
    visualMetrics: document.getElementById('visual-metrics'),
    emotionMetrics: document.getElementById('emotion-metrics'),
    recommendationsList: document.getElementById('recommendations-list'),
    transcriptContent: document.getElementById('transcript-content'),
    downloadReportBtn: document.getElementById('download-report-btn'),
    newAnalysisBtn: document.getElementById('new-analysis-btn'),
    // Error section
    errorMessage: document.getElementById('error-message'),
    errorDetails: document.getElementById('error-details'),
    errorStack: document.getElementById('error-stack'),
    retryBtn: document.getElementById('retry-btn'),
    backToUploadBtn: document.getElementById('back-to-upload-btn'),
    // Common
    loadingOverlay: document.getElementById('loadingOverlay'),
    toastContainer: document.getElementById('toastContainer')
};

// ===== INITIALIZATION =====
document.addEventListener('DOMContentLoaded', function() {
    initializeNavigation();
    initializeUploadSection();
    initializeRealtimeSection();
    initializeSocketConnection();
    initializeCharts();
    initializeMobileMenu();
    
    // Ensure proper initial page display on mobile
    showPage('landing');
    
    // Add mobile-specific event listeners
    if (window.innerWidth <= 768) {
        // Add touch event support for mobile navigation
        elements.navLinks.forEach(link => {
            link.addEventListener('touchstart', function() {
                this.style.transform = 'scale(0.95)';
            });
            
            link.addEventListener('touchend', function() {
                this.style.transform = 'scale(1)';
            });
        });
    }
});

// ===== NAVIGATION =====
function initializeNavigation() {
    // Navigation links
    elements.navLinks.forEach(link => {
        link.addEventListener('click', (e) => {
            const page = link.getAttribute('data-page');
            const href = link.getAttribute('href');

            // If it's an internal page navigation (has data-page and href is #)
            if (page && (href === '#' || href === 'javascript:void(0)')) {
                e.preventDefault();
                showPage(page);
                closeMobileMenu(); // Close mobile menu when navigating
            }
            // If it's an external link (has a real URL), allow normal navigation
        });
    });

    // Mode cards
    elements.modeCards.forEach(card => {
        card.addEventListener('click', () => {
            const page = card.getAttribute('data-page');
            showPage(page);
            closeMobileMenu(); // Close mobile menu when navigating
        });
    });
}

// ===== MOBILE MENU =====
function initializeMobileMenu() {
    const mobileMenuBtn = document.getElementById('mobileMenuBtn');
    const nav = document.getElementById('mainNav');
    
    if (!mobileMenuBtn || !nav) return;
    
    // Create overlay element
    const overlay = document.createElement('div');
    overlay.className = 'nav-overlay';
    document.body.appendChild(overlay);
    
    // Toggle mobile menu
    mobileMenuBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        toggleMobileMenu();
    });
    
    // Close menu when clicking overlay
    overlay.addEventListener('click', () => {
        closeMobileMenu();
    });
    
    // Close menu when clicking outside
    document.addEventListener('click', (e) => {
        if (!nav.contains(e.target) && !mobileMenuBtn.contains(e.target)) {
            closeMobileMenu();
        }
    });
    
    // Close menu on escape key
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            closeMobileMenu();
        }
    });
    
    // Close menu on window resize to desktop
    window.addEventListener('resize', () => {
        if (window.innerWidth > 768) {
            closeMobileMenu();
        }
    });
}

function toggleMobileMenu() {
    const mobileMenuBtn = document.getElementById('mobileMenuBtn');
    const nav = document.getElementById('mainNav');
    const overlay = document.querySelector('.nav-overlay');
    
    if (!mobileMenuBtn || !nav || !overlay) return;
    
    const isOpen = nav.classList.contains('active');
    
    if (isOpen) {
        closeMobileMenu();
    } else {
        openMobileMenu();
    }
}

function openMobileMenu() {
    const mobileMenuBtn = document.getElementById('mobileMenuBtn');
    const nav = document.getElementById('mainNav');
    const overlay = document.querySelector('.nav-overlay');
    
    if (!mobileMenuBtn || !nav || !overlay) return;
    
    mobileMenuBtn.classList.add('active');
    nav.classList.add('active');
    overlay.classList.add('active');
    document.body.style.overflow = 'hidden'; // Prevent background scrolling
}

function closeMobileMenu() {
    const mobileMenuBtn = document.getElementById('mobileMenuBtn');
    const nav = document.getElementById('mainNav');
    const overlay = document.querySelector('.nav-overlay');
    
    if (!mobileMenuBtn || !nav || !overlay) return;
    
    mobileMenuBtn.classList.remove('active');
    nav.classList.remove('active');
    overlay.classList.remove('active');
    document.body.style.overflow = ''; // Restore scrolling
}

function showPage(pageName) {
    console.log(`Switching to page: ${pageName}`);
    
    // Hide all pages
    Object.values(elements.pages).forEach(page => {
        if (page) {
            page.classList.remove('active');
            // Ensure page is hidden on mobile
            page.style.display = 'none';
        }
    });

    // Show selected page
    if (elements.pages[pageName]) {
        elements.pages[pageName].classList.add('active');
        elements.pages[pageName].style.display = 'block';
        currentPage = pageName;
        console.log(`Page ${pageName} is now active`);
    } else {
        console.error(`Page ${pageName} not found`);
    }

    // Update active nav link
    elements.navLinks.forEach(link => {
        link.classList.remove('active');
        if (link.getAttribute('data-page') === pageName) {
            link.classList.add('active');
        }
    });

    // Handle page-specific initialization
    if (pageName === 'realtime') {
        initializeMediaDevices();
    } else if (pageName === 'upload') {
        resetUploadSection();
    } else if (pageName === 'landing') {
        stopMediaTracks();
    }
    
    // Force a reflow to ensure proper display on mobile
    if (elements.pages[pageName]) {
        elements.pages[pageName].offsetHeight;
    }
}

// ===== UPLOAD SECTION =====
function initializeUploadSection() {
    // Prevent multiple event listeners
    if (elements.browseBtn.dataset.initialized) {
        return;
    }
    elements.browseBtn.dataset.initialized = 'true';
    
    // File input handling
    elements.browseBtn.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        elements.fileInput.value = '';
        elements.fileInput.click();
    });

    elements.fileInput.addEventListener('change', handleFileSelect);

    // Drag and drop
    elements.uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        elements.uploadArea.classList.add('dragover');
    });

    elements.uploadArea.addEventListener('dragleave', () => {
        elements.uploadArea.classList.remove('dragover');
    });

    elements.uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        elements.uploadArea.classList.remove('dragover');

        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // Click to select file (only if not clicking on browse button)
    if (!elements.uploadArea.dataset.initialized) {
        elements.uploadArea.dataset.initialized = 'true';
        elements.uploadArea.addEventListener('click', (e) => {
            // Don't trigger if clicking on the browse button (it has its own handler)
            if (e.target === elements.browseBtn || elements.browseBtn.contains(e.target)) {
                return;
            }
            elements.fileInput.value = '';
            elements.fileInput.click();
        });
    }

    // Remove file
    elements.removeFile.addEventListener('click', (e) => {
        e.stopPropagation();
        resetUploadSection();
    });

    // Upload button
    elements.uploadBtn.addEventListener('click', startAnalysis);
}

function handleFileSelect(e) {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
}

let selectedFile = null;

function handleFile(file) {
    if (!isValidFile(file)) {
        showToast('Please select a valid audio or video file', 'error');
        return;
    }

    // Display file info
    elements.fileName.textContent = file.name;
    elements.fileSize.textContent = formatFileSize(file.size);
    elements.fileInfo.style.display = 'flex';

    // Show video preview for video files
    if (file.type.startsWith('video/')) {
        showVideoPreview(file);
    } else if (file.type.startsWith('audio/')) {
        // For audio files, you might want to show an audio player
        showAudioPreview(file);
    }
}

function showVideoPreview(file) {
    const videoPreview = document.getElementById('video-preview');
    const previewVideo = document.getElementById('preview-video');

    // Hide the upload content and show the video preview
    document.querySelector('.upload-content').style.display = 'none';
    videoPreview.style.display = 'block';

    // Create a URL for the video file
    const videoURL = URL.createObjectURL(file);
    previewVideo.src = videoURL;

    // Set up event listener to clean up URL when done
    previewVideo.onload = function() {
        URL.revokeObjectURL(videoURL);
    };
}

function showAudioPreview(file) {
    // Similar to showVideoPreview but for audio files
    const videoPreview = document.getElementById('video-preview');
    const previewVideo = document.getElementById('preview-video');

    document.querySelector('.upload-content').style.display = 'none';
    videoPreview.style.display = 'block';

    // Change the video element to audio controls
    previewVideo.innerHTML = `
        <audio controls style="width: 100%; margin-top: 20px;">
            Your browser does not support the audio element.
        </audio>
    `;

    const audioURL = URL.createObjectURL(file);
    previewVideo.querySelector('audio').src = audioURL;
}

function isValidFile(file) {
    const allowedExtensions = ['.mp4', '.mov', '.mkv', '.webm', '.mp3', '.wav', '.m4a', '.aac'];
    const extension = '.' + file.name.split('.').pop().toLowerCase();
    return allowedExtensions.includes(extension) && file.size <= 150 * 1024 * 1024; // 150MB
}

function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

function resetUploadSection() {
    elements.fileInput.value = '';
    elements.fileInfo.style.display = 'none';

    // Hide video preview and show upload content again
    const videoPreview = document.getElementById('video-preview');
    if (videoPreview) {
        videoPreview.style.display = 'none';
    }
    document.querySelector('.upload-content').style.display = 'block';
}

async function startAnalysis() {
    // Get file directly from the input
    const files = elements.fileInput.files;
    if (!files || files.length === 0) {
        showToast('Please select a file first', 'error');
        return;
    }

    const file = files[0];
    if (!isValidFile(file)) {
        showToast('Please select a valid audio or video file', 'error');
        return;
    }

    // Hide preview and show processing
    const videoPreview = document.getElementById('video-preview');
    if (videoPreview) {
        videoPreview.style.display = 'none';
    }

    showLoading(true);

    try {
        const formData = new FormData();
        formData.append('file', file);
        formData.append('async', elements.asyncMode.checked ? 'true' : 'false');

        console.log('Uploading file:', file.name, 'Size:', file.size);

        const response = await fetch('/analyze', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const errorText = await response.text();
            throw new Error(errorText || `Server error: ${response.status}`);
        }

        const data = await response.json();
        currentJobId = data.job_id;
        showPage('processing');
        monitorJobProgress();

    } catch (error) {
        console.error('Upload error:', error);
        showLoading(false);
        showError('Upload failed', error.message);
    }
}


// ===== PROCESSING SECTION =====
function monitorJobProgress() {
    // Reset progress UI
    updateProgress(0, 'Queued');
    updateStepStatus('step-upload', 'completed');
    updateStepStatus('step-transcribe', 'pending');
    updateStepStatus('step-analyze', 'pending');
    updateStepStatus('step-complete', 'pending');

    // Set up interval to check job status
    jobCheckInterval = setInterval(async () => {
        try {
            const response = await fetch(`/job/${currentJobId}`);
            const job = await response.json();

            if (job.status === 'processing') {
                // Use backend progress with smooth animation
                let progress = job.progress || 0;
                console.log(`Job progress: ${progress}%, step: ${job.step}`);
                updateProgress(progress, getStatusText(job.step));

                // Update step statuses based on current step
                updateStepStatus('step-transcribe', job.step === 'transcribe' ? 'active' : 
                    (progress > 40 ? 'completed' : 'pending'));
                updateStepStatus('step-analyze', job.step === 'analyze' ? 'active' : 
                    (progress > 80 ? 'completed' : (progress > 40 ? 'pending' : 'pending')));
                updateStepStatus('step-complete', job.step === 'generate_report' ? 'active' : 
                    (progress >= 100 ? 'completed' : 'pending'));

            } else if (job.status === 'done') {
                clearInterval(jobCheckInterval);
                updateProgress(100, 'Complete');
                updateStepStatus('step-transcribe', 'completed');
                updateStepStatus('step-analyze', 'completed');
                updateStepStatus('step-complete', 'completed');

                // Show results after a brief delay
                setTimeout(() => {
                    showResults(job.result);
                }, 1000);
            } else if (job.status === 'failed') {
                clearInterval(jobCheckInterval);
                showError('Analysis failed', job.error);
            }
        } catch (error) {
            console.error('Error checking job status:', error);
        }
    }, 1000); // Check more frequently for smoother updates
}

function getStatusText(step) {
    const statusMap = {
        'transcribe': 'Converting speech to text...',
        'analyze': 'Analyzing communication patterns...',
        'generate_report': 'Generating your report...',
        'complete': 'Analysis complete!'
    };
    return statusMap[step] || 'Processing...';
}


function updateProgress(percentage, status) {
    if (elements.progressPercentage) {
        elements.progressPercentage.textContent = `${percentage}%`;
    }

    // Update status text
    const statusElement = document.querySelector('.progress-status');
    if (statusElement) {
        statusElement.textContent = status;
    }

    // Update progress ring with smooth animation
    const circle = document.querySelector('.progress-ring-fill');
    if (circle) {
        const radius = circle.r.baseVal.value;
        const circumference = 2 * Math.PI * radius;
        const offset = circumference - (percentage / 100) * circumference;
        
        // Add smooth transition
        circle.style.transition = 'stroke-dashoffset 0.5s ease-in-out';
        circle.style.strokeDasharray = `${circumference} ${circumference}`;
        circle.style.strokeDashoffset = offset;
    }
}

function updateStepStatus(stepId, status) {
    const step = document.getElementById(stepId);
    if (!step) return;

    const icon = step.querySelector('.step-icon');
    if (!icon) return;

    // Reset all statuses
    step.classList.remove('active', 'completed');

    // Apply new status
    if (status === 'active') {
        step.classList.add('active');
        icon.textContent = '⏳';
        // Add pulsing animation
        icon.style.animation = 'pulse 1.5s infinite';
    } else if (status === 'completed') {
        step.classList.add('completed');
        icon.textContent = '✓';
        icon.style.animation = 'none';
    } else if (status === 'pending') {
        icon.textContent = '○';
        icon.style.animation = 'none';
    }
}
// ===== RESULTS SECTION =====
function showResults(result) {
    if (!result) {
        showError('No results', 'The analysis did not return any results.');
        return;
    }
    
    showPage('results');
    showLoading(false);
    
    // Update overall score
    const overallScore = result.summary?.overall_score || 0;
    elements.overallScore.textContent = overallScore;
    
    // Update score ring
    const scoreRing = document.getElementById('score-ring');
    if (scoreRing) {
        const radius = scoreRing.r.baseVal.value;
        const circumference = 2 * Math.PI * radius;
        const offset = circumference - (overallScore / 100) * circumference;
        scoreRing.style.strokeDasharray = `${circumference} ${circumference}`;
        scoreRing.style.strokeDashoffset = offset;
    }
    
    // Update metric scores
    elements.wpmScore.textContent = `${Math.round(result.metrics?.wpm || 0)} WPM`;
    elements.fillerScore.textContent = `${Math.round(result.metrics?.fillers_per_minute || 0)}/min`;
    elements.eyeContactScore.textContent = `${Math.round(result.metrics?.eye_contact_pct || 0)}%`;
    elements.sentimentScore.textContent = result.metrics?.sentiment_label || 'Neutral';
    
    // Update detailed metrics
    updateDetailedMetrics(result);
    
    // Update recommendations
    updateRecommendations(result.recommendations || []);
    
    // Update transcript preview
    updateTranscriptPreview(result.summary?.text_snippet || '');
    
    // Set up download button
    elements.downloadReportBtn.onclick = () => {
        window.open(`/download_report/${currentJobId}`, '_blank');
    };
    
    // Set up new analysis button
    elements.newAnalysisBtn.onclick = () => {
        showPage('upload');
    };
    
    // Initialize performance chart
    initializePerformanceChart(result.metrics);
}

function getAudioEmotionDisplay(audioEmotionLabel) {
    if (!audioEmotionLabel) return 'Unknown';
    if (audioEmotionLabel === 'windows_unsupported') return 'Not Available (Windows)';
    if (audioEmotionLabel === 'unknown') return 'Unknown';
    if (audioEmotionLabel === 'error') return 'Analysis Error';
    
    // Capitalize and format emotion labels
    const emotionMap = {
        'happy': 'Happy',
        'sad': 'Sad',
        'neutral': 'Neutral',
        'angry': 'Angry',
        'fearful': 'Fearful',
        'surprised': 'Surprised',
        'disgusted': 'Disgusted'
    };
    
    return emotionMap[audioEmotionLabel.toLowerCase()] || audioEmotionLabel;
}

function updateDetailedMetrics(result) {
    // Speech metrics
    const speechMetrics = `
        <div class="metric-item">
            <span class="metric-label">Words per Minute</span>
            <span class="metric-value">${Math.round(result.metrics?.wpm || 0)}</span>
        </div>
        <div class="metric-item">
            <span class="metric-label">Filler Words</span>
            <span class="metric-value">${result.metrics?.fillers_total || 0}</span>
        </div>
        <div class="metric-item">
            <span class="metric-label">Filler Rate</span>
            <span class="metric-value">${Math.round(result.metrics?.fillers_per_minute || 0)}/min</span>
        </div>
        <div class="metric-item">
            <span class="metric-label">Speech Duration</span>
            <span class="metric-value">${Math.round(result.metrics?.duration_seconds || 0)}s</span>
        </div>
    `;
    elements.speechMetrics.innerHTML = speechMetrics;
    
    // Visual metrics
    const visualMetrics = `
        <div class="metric-item">
            <span class="metric-label">Eye Contact</span>
            <span class="metric-value">${Math.round(result.metrics?.eye_contact_pct || 0)}%</span>
        </div>
        <div class="metric-item">
            <span class="metric-label">Posture (Slouch)</span>
            <span class="metric-value">${Math.round(result.metrics?.slouch_pct || 0)}%</span>
        </div>
        <div class="metric-item">
            <span class="metric-label">Stability</span>
            <span class="metric-value">${(result.metrics?.stability || 0).toFixed(4)}</span>
        </div>
    `;
    elements.visualMetrics.innerHTML = visualMetrics;
    
    // Emotion metrics
    const emotionMetrics = `
        <div class="metric-item">
            <span class="metric-label">Sentiment</span>
            <span class="metric-value">${result.metrics?.sentiment_label || 'Neutral'}</span>
        </div>
        <div class="metric-item">
            <span class="metric-label">Confidence</span>
            <span class="metric-value">${Math.round((result.metrics?.sentiment_score || 0) * 100)}%</span>
        </div>
        <div class="metric-item">
            <span class="metric-label">Audio Emotion</span>
            <span class="metric-value">${getAudioEmotionDisplay(result.metrics?.audio_emotion_label)}</span>
        </div>
    `;
    elements.emotionMetrics.innerHTML = emotionMetrics;
}

function updateRecommendations(recommendations) {
    if (!recommendations || recommendations.length === 0) {
        elements.recommendationsList.innerHTML = `
            <div class="recommendation-item">
                <div class="recommendation-icon">✓</div>
                <div class="recommendation-text">No specific recommendations at this time.</div>
            </div>
        `;
        return;
    }
    
    elements.recommendationsList.innerHTML = recommendations.map(rec => `
        <div class="recommendation-item">
            <div class="recommendation-icon">💡</div>
            <div class="recommendation-text">${rec}</div>
        </div>
    `).join('');
}

function updateTranscriptPreview(text) {
    if (!text || text.trim() === '') {
        elements.transcriptContent.innerHTML = '<p class="text-muted">No transcript available</p>';
        return;
    }
    
    // Limit preview length
    const previewText = text.length > 1000 ? text.substring(0, 1000) + '...' : text;
    elements.transcriptContent.textContent = previewText;
}

function initializePerformanceChart(metrics) {
    const ctx = document.getElementById('performanceChart')?.getContext('2d');
    if (!ctx) return;
    
    // Destroy existing chart if it exists
    if (charts.performance) {
        charts.performance.destroy();
    }
    
    const data = {
        labels: ['Clarity', 'Engagement', 'Confidence', 'Pace', 'Composure'],
        datasets: [{
            label: 'Performance Score',
            data: [
                Math.min(metrics?.wpm || 0 / 2, 100), // Clarity from WPM
                metrics?.eye_contact_pct || 0, // Engagement
                100 - Math.min((metrics?.fillers_per_minute || 0) * 4, 100), // Confidence
                Math.min(metrics?.wpm || 0, 200) / 2, // Pace
                100 - (metrics?.slouch_pct || 0) // Composure
            ],
            backgroundColor: 'rgba(99, 102, 241, 0.2)',
            borderColor: 'rgba(99, 102, 241, 1)',
            pointBackgroundColor: 'rgba(99, 102, 241, 1)',
            pointBorderColor: '#fff',
            pointHoverBackgroundColor: '#fff',
            pointHoverBorderColor: 'rgba(99, 102, 241, 1)',
            pointRadius: 5,
            pointHoverRadius: 7
        }]
    };
    
    const config = {
        type: 'radar',
        data: data,
        options: {
            scales: {
                r: {
                    angleLines: {
                        display: true
                    },
                    suggestedMin: 0,
                    suggestedMax: 100
                }
            },
            plugins: {
                legend: {
                    display: false
                }
            }
        }
    };
    
    charts.performance = new Chart(ctx, config);
}

// ===== REAL-TIME ANALYSIS SECTION =====
function initializeRealtimeSection() {
    elements.startBtn.addEventListener('click', startRealtimeSession);
    elements.stopBtn.addEventListener('click', stopRealtimeSession);
    elements.downloadRealtimeReport.addEventListener('click', downloadRealtimeReport);
}

async function initializeMediaDevices() {
    try {
        // Check if media devices are available
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            showPermissionRequest(true, 'Your browser does not support camera and microphone access');
            return;
        }
        
        // Try to get media devices to check permissions
        await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
        showPermissionRequest(false);
        
    } catch (error) {
        console.error('Error accessing media devices:', error);
        showPermissionRequest(true, 'Please allow camera and microphone access to use real-time analysis');
    }
}

function showPermissionRequest(show, message) {
    if (elements.permissionRequest) {
        if (show) {
            elements.permissionRequest.style.display = 'block';
            if (message) {
                elements.permissionRequest.querySelector('p').textContent = message;
            }
        } else {
            elements.permissionRequest.style.display = 'none';
        }
    }
}

async function startRealtimeSession() {
    try {
        showLoading(true);
        
        // Get media stream
        mediaStream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                frameRate: { ideal: 15 }
            },
            audio: {
                echoCancellation: true,
                noiseSuppression: true,
                sampleRate: 16000,
                channelCount: 1
            }
        });
        
        // Set up video element
        elements.localVideo.srcObject = mediaStream;
        
        // Initialize MediaRecorder for audio
        setupMediaRecorder();
        
        // Start frame analysis
        startFrameAnalysis();
        
        // Update UI
        elements.startBtn.disabled = true;
        elements.stopBtn.disabled = false;
        updateStatus('active', 'Recording in progress');
        startSessionTimer();
        
        // Notify server
        if (socket) {
            socket.emit('start_recording');
        }
        
        isRecording = true;
        showLoading(false);
        
    } catch (error) {
        console.error('Error starting real-time session:', error);
        showLoading(false);
        showError('Failed to start session', error.message);
    }
}

function setupMediaRecorder() {
    if (!mediaStream) return;
    
    const audioTrack = mediaStream.getAudioTracks()[0];
    if (!audioTrack) {
        console.warn('No audio track available');
        return;
    }
    
    const audioStream = new MediaStream([audioTrack]);
    
    try {
        mediaRecorder = new MediaRecorder(audioStream, {
            mimeType: 'audio/webm;codecs=opus',
            audioBitsPerSecond: 128000
        });
        
        recordedChunks = [];
        
        mediaRecorder.ondataavailable = (event) => {
            if (event.data.size > 0) {
                recordedChunks.push(event.data);
                
                // Convert blob to base64 and send to server
                const reader = new FileReader();
                reader.onload = () => {
                    const base64data = reader.result.split(',')[1];
                    if (socket && base64data) {
                        socket.emit('audio_chunk', { audio: base64data });
                    }
                };
                reader.readAsDataURL(event.data);
            }
        };
        
        mediaRecorder.start(1000); // Collect data every second
        
    } catch (error) {
        console.error('Error setting up MediaRecorder:', error);
        // Fallback to manual audio processing if MediaRecorder isn't supported
        manualAudioProcessing(audioStream);
    }
}

function manualAudioProcessing(audioStream) {
    // This is a fallback for browsers that don't support the specific mimeType
    console.warn('MediaRecorder with preferred mimeType not supported, using fallback');
    
    try {
        mediaRecorder = new MediaRecorder(audioStream);
        
        recordedChunks = [];
        
        mediaRecorder.ondataavailable = (event) => {
            if (event.data.size > 0) {
                recordedChunks.push(event.data);
                
                const reader = new FileReader();
                reader.onload = () => {
                    const base64data = reader.result.split(',')[1];
                    if (socket && base64data) {
                        socket.emit('audio_chunk', { audio: base64data });
                    }
                };
                reader.readAsDataURL(event.data);
            }
        };
        
        mediaRecorder.start(1000);
        
    } catch (fallbackError) {
        console.error('Fallback MediaRecorder also failed:', fallbackError);
        showError('Audio recording not supported', 'Your browser does not support the required audio recording features.');
    }
}

function startFrameAnalysis() {
    if (!mediaStream) return;
    
    const videoTrack = mediaStream.getVideoTracks()[0];
    if (!videoTrack) return;
    
    // Create a separate video element for frame processing
    const processingVideo = document.createElement('video');
    processingVideo.srcObject = new MediaStream([videoTrack]);
    processingVideo.play();
    
    // Process frames at a reduced rate to save CPU
    let frameCount = 0;
    const processFrame = () => {
        if (!isRecording) return;
        
        frameCount++;
        
        // Only process every 5th frame to reduce load
        if (frameCount % 5 === 0) {
            captureAndProcessFrame(processingVideo);
        }
        
        requestAnimationFrame(processFrame);
    };
    
    processingVideo.addEventListener('playing', () => {
        requestAnimationFrame(processFrame);
    });
}

function captureAndProcessFrame(videoElement) {
    if (videoElement.readyState !== videoElement.HAVE_ENOUGH_DATA) return;
    
    // Create canvas to capture frame
    const canvas = document.createElement('canvas');
    canvas.width = videoElement.videoWidth;
    canvas.height = videoElement.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(videoElement, 0, 0, canvas.width, canvas.height);
    
    // Convert to base64 for sending to server
    const imageData = canvas.toDataURL('image/jpeg', 0.8);
    
    // Send to server for processing
    if (socket) {
        socket.emit('video_frame', { frame: imageData });
    }
}

function stopRealtimeSession() {
    isRecording = false;
    
    // Stop media recorder
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
    }
    
    // Stop media stream
    stopMediaTracks();
    
    // Stop timer
    stopSessionTimer();
    
    // Update UI
    elements.startBtn.disabled = false;
    elements.stopBtn.disabled = true;
    updateStatus('inactive', 'Session completed');
    
    // Notify server
    if (socket) {
        socket.emit('stop_recording');
    }
}

function stopMediaTracks() {
    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }
    
    if (elements.localVideo) {
        elements.localVideo.srcObject = null;
    }
}

function startSessionTimer() {
    sessionStartTime = Date.now();
    
    if (sessionTimer) clearInterval(sessionTimer);
    
    sessionTimer = setInterval(() => {
        const elapsed = Date.now() - sessionStartTime;
        const minutes = Math.floor(elapsed / 60000);
        const seconds = Math.floor((elapsed % 60000) / 1000);
        
        const timerElement = document.querySelector('.video-timer');
        if (timerElement) {
            timerElement.textContent = `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
        }
    }, 1000);
}

function stopSessionTimer() {
    if (sessionTimer) {
        clearInterval(sessionTimer);
        sessionTimer = null;
    }
    
    const timerElement = document.querySelector('.video-timer');
    if (timerElement) {
        timerElement.textContent = '00:00';
    }
}

function updateStatus(status, text) {
    if (elements.statusIndicator) {
        elements.statusIndicator.className = 'status-indicator';
        if (status === 'active') {
            elements.statusIndicator.classList.add('active');
        }
    }
    
    if (elements.statusText) {
        elements.statusText.textContent = text;
    }
}

function downloadRealtimeReport() {
    if (socket) {
        // The server will handle generating and serving the PDF
        window.open(`/download_realtime_report/${socket.id}`, '_blank');
    }
}

// ===== SOCKET.IO INTEGRATION =====
function initializeSocketConnection() {
    socket = io();
    
    socket.on('connect', () => {
        console.log('Connected to server with ID:', socket.id);
        showToast('Connected to analysis server', 'success');
    });
    
    socket.on('disconnect', () => {
        console.log('Disconnected from server');
        showToast('Disconnected from server', 'warning');
    });
    
    socket.on('connected', (data) => {
        console.log('Session established:', data.session_id);
    });
    
    socket.on('recording_started', (data) => {
        console.log('Recording started:', data.status);
        showToast('Recording started', 'success');
    });
    
    socket.on('recording_stopped', (data) => {
        console.log('Recording stopped:', data.status);
        showToast('Recording stopped', 'info');
        
        // Update session summary
        updateSessionSummary(data.summary);
    });
    
    socket.on('transcript_update', (data) => {
        updateRealtimeTranscript(data);
    });
    
    socket.on('processed_frame', (data) => {
        updateRealtimeMetrics(data);
    });
    
    socket.on('processing_error', (data) => {
        console.error('Processing error:', data.error);
        showToast('Processing error: ' + data.error, 'error');
    });
}

function updateRealtimeTranscript(data) {
    if (!elements.transcriptText) return;
    
    // Remove placeholder if it exists
    const placeholder = elements.transcriptText.querySelector('.transcript-placeholder');
    if (placeholder) {
        placeholder.remove();
    }
    
    // Add new text with highlighting for recent additions
    const newTextEl = document.createElement('div');
    newTextEl.className = 'transcript-segment';
    newTextEl.innerHTML = `<span class="text-primary">${data.new_text}</span>`;
    
    elements.transcriptText.appendChild(newTextEl);
    
    // Auto-scroll to bottom
    elements.transcriptText.scrollTop = elements.transcriptText.scrollHeight;
    
    // Update word metrics
    if (elements.wordsValue) {
        elements.wordsValue.textContent = data.word_count || 0;
    }
    
    if (elements.wpmValue) {
        elements.wpmValue.textContent = Math.round(data.wpm || 0);
    }
    
    if (elements.fillersValue) {
        elements.fillersValue.textContent = data.fillers || 0;
    }
}

function updateRealtimeMetrics(data) {
    // Update metric values
    if (data.metrics) {
        if (elements.eyeContactValue) {
            elements.eyeContactValue.textContent = Math.round((data.metrics.eye_contact || 0) * 100) + '%';
        }
        
        if (elements.postureValue) {
            elements.postureValue.textContent = Math.round((data.metrics.posture || 0) * 100) + '%';
        }
        
        if (elements.gesturesValue) {
            elements.gesturesValue.textContent = Math.round((data.metrics.gestures || 0) * 100) + '%';
        }
        
        if (elements.wpmValue) {
            elements.wpmValue.textContent = Math.round(data.metrics.wpm || 0);
        }
        
        if (elements.fillersValue) {
            elements.fillersValue.textContent = data.metrics.fillers || 0;
        }
        
        if (elements.wordsValue) {
            elements.wordsValue.textContent = data.metrics.word_count || 0;
        }
        
        // Update real-time chart
        updateRealtimeChart(data.metrics);
    }
    
    // Update suggestions
    if (data.suggestions && data.suggestions.length > 0) {
        updateRealtimeSuggestions(data.suggestions);
    }
}

function updateRealtimeSuggestions(suggestions) {
    if (!elements.suggestionsList) return;
    
    elements.suggestionsList.innerHTML = suggestions.map(suggestion => `
        <div class="suggestion-item">
            <i class="fas fa-lightbulb suggestion-icon"></i>
            <div class="suggestion-content">
                <div class="suggestion-text">${suggestion}</div>
            </div>
        </div>
    `).join('');
}

function updateSessionSummary(summary) {
    if (!summary || !elements.summaryContent) return;
    
    // Remove placeholder if it exists
    const placeholder = elements.summaryContent.querySelector('.summary-placeholder');
    if (placeholder) {
        placeholder.remove();
    }
    
    // Format duration
    const minutes = Math.floor(summary.duration / 60);
    const seconds = Math.round(summary.duration % 60);
    const durationStr = `${minutes}m ${seconds}s`;
    
    // Create summary HTML
    elements.summaryContent.innerHTML = `
        <div class="summary-item">
            <span class="summary-label">Duration</span>
            <span class="summary-value">${durationStr}</span>
        </div>
        <div class="summary-item">
            <span class="summary-label">Words Spoken</span>
            <span class="summary-value">${summary.total_words || 0}</span>
        </div>
        <div class="summary-item">
            <span class="summary-label">Average WPM</span>
            <span class="summary-value">${Math.round(summary.average_wpm || 0)}</span>
        </div>
        <div class="summary-item">
            <span class="summary-label">Filler Words</span>
            <span class="summary-value">${summary.total_fillers || 0}</span>
        </div>
        <div class="summary-item">
            <span class="summary-label">Eye Contact</span>
            <span class="summary-value">${Math.round((summary.eye_contact || 0) * 100)}%</span>
        </div>
        <div class="summary-item">
            <span class="summary-label">Posture Score</span>
            <span class="summary-value">${Math.round((summary.posture || 0) * 100)}%</span>
        </div>
    `;
    
    // Show sentiment breakdown if available
    if (summary.sentiment_breakdown) {
        const sentimentSection = document.getElementById('sentimentBreakdown');
        if (sentimentSection) {
            sentimentSection.style.display = 'block';
            
            // Update sentiment bars
            updateSentimentBars(summary.sentiment_breakdown);
        }
    }
    
    // Show download button if PDF is available
    if (summary.pdf_report) {
        elements.downloadRealtimeReport.style.display = 'block';
    }
}

function updateSentimentBars(breakdown) {
    const total = breakdown.positive + breakdown.negative + breakdown.neutral;
    if (total === 0) return;
    
    const positivePercent = Math.round((breakdown.positive / total) * 100);
    const negativePercent = Math.round((breakdown.negative / total) * 100);
    const neutralPercent = Math.round((breakdown.neutral / total) * 100);
    
    // Update bar widths
    document.querySelectorAll('.sentiment-bar-fill').forEach(bar => {
        const sentiment = bar.parentElement.parentElement.classList[1];
        let value = 0;
        
        if (sentiment === 'positive') value = positivePercent;
        else if (sentiment === 'negative') value = negativePercent;
        else if (sentiment === 'neutral') value = neutralPercent;
        
        bar.style.width = `${value}%`;
        bar.setAttribute('data-value', value);
        
        // Update value text
        const valueElement = bar.parentElement.querySelector('.sentiment-value');
        if (valueElement) {
            valueElement.textContent = value;
        }
    });
}

// ===== CHARTS =====
function initializeCharts() {
    // Initialize metrics chart for real-time dashboard
    const metricsCtx = document.getElementById('metricsChart')?.getContext('2d');
    if (metricsCtx) {
        charts.metrics = new Chart(metricsCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: 'Eye Contact',
                        data: [],
                        borderColor: 'rgb(16, 185, 129)',
                        backgroundColor: 'rgba(16, 185, 129, 0.1)',
                        tension: 0.4,
                        fill: true
                    },
                    {
                        label: 'Posture',
                        data: [],
                        borderColor: 'rgb(59, 130, 246)',
                        backgroundColor: 'rgba(59, 130, 246, 0.1)',
                        tension: 0.4,
                        fill: true
                    },
                    {
                        label: 'Gestures',
                        data: [],
                        borderColor: 'rgb(139, 92, 246)',
                        backgroundColor: 'rgba(139, 92, 246, 0.1)',
                        tension: 0.4,
                        fill: true
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 100,
                        ticks: {
                            callback: function(value) {
                                return value + '%';
                            }
                        }
                    }
                },
                plugins: {
                    legend: {
                        position: 'top',
                    },
                    title: {
                        display: false
                    }
                }
            }
        });
    }
}

function updateRealtimeChart(metrics) {
    if (!charts.metrics) return;
    
    const chart = charts.metrics;
    const now = new Date().toLocaleTimeString();
    
    // Add new data point
    if (chart.data.labels.length > 10) {
        chart.data.labels.shift();
        chart.data.datasets.forEach(dataset => {
            dataset.data.shift();
        });
    }
    
    chart.data.labels.push(now);
    
    // Update datasets
    chart.data.datasets[0].data.push(Math.round((metrics.eye_contact || 0) * 100));
    chart.data.datasets[1].data.push(Math.round((metrics.posture || 0) * 100));
    chart.data.datasets[2].data.push(Math.round((metrics.gestures || 0) * 100));
    
    chart.update('none');
}

// ===== ERROR HANDLING =====
function showError(title, message) {
    console.error('Error:', title, message);
    
    if (elements.errorMessage) {
        elements.errorMessage.textContent = title;
    }
    
    if (elements.errorStack) {
        elements.errorStack.textContent = message;
    }
    
    if (message) {
        elements.errorDetails.style.display = 'block';
    }
    
    // Set up retry button
    elements.retryBtn.onclick = () => {
        if (currentPage === 'upload') {
            startAnalysis();
        } else if (currentPage === 'realtime') {
            startRealtimeSession();
        }
    };
    
    // Set up back button
    elements.backToUploadBtn.onclick = () => {
        showPage('upload');
    };
    
    showPage('error');
    showLoading(false);
}

// ===== UTILITY FUNCTIONS =====
function showLoading(show) {
    if (elements.loadingOverlay) {
        if (show) {
            elements.loadingOverlay.classList.add('active');
        } else {
            elements.loadingOverlay.classList.remove('active');
        }
    }
}

function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    
    const icons = {
        info: 'ℹ️',
        success: '✅',
        warning: '⚠️',
        error: '❌'
    };
    
    toast.innerHTML = `
        <span class="toast-icon">${icons[type] || icons.info}</span>
        <span class="toast-message">${message}</span>
        <button class="toast-close">&times;</button>
    `;
    
    elements.toastContainer.appendChild(toast);
    
    // Auto remove after 5 seconds
    setTimeout(() => {
        toast.remove();
    }, 5000);
    
    // Close button
    toast.querySelector('.toast-close').addEventListener('click', () => {
        toast.remove();
    });
}

// ===== WINDOW EVENT HANDLERS =====
window.addEventListener('beforeunload', () => {
    // Clean up resources when leaving the page
    stopMediaTracks();
    
    if (socket) {
        socket.disconnect();
    }
    
    if (jobCheckInterval) {
        clearInterval(jobCheckInterval);
    }
    
    if (sessionTimer) {
        clearInterval(sessionTimer);
    }
});

// Export functions for global access (if needed)
window.app = {
    showPage,
    startAnalysis,
    startRealtimeSession,
    stopRealtimeSession,
    showToast
};
