/* ==========================================================================
   Neural Video Compressor - Application Logic
   ========================================================================== */

const API_BASE = '';

const App = {
  /* ── State ── */
  state: {
    currentFile: null,
    jobId: null,
    jobResult: null,
    objectURL: null,
    isProcessing: false,
  },

  /* ── DOM Cache ── */
  els: {},

  /* ── Constants ── */
  ALLOWED_TYPES: ['video/mp4', 'video/x-msvideo', 'video/quicktime', 'video/x-matroska', 'video/webm'],
  ALLOWED_EXTENSIONS: ['.mp4', '.avi', '.mov', '.mkv', '.webm'],
  MAX_FILE_SIZE: 500 * 1024 * 1024, // 500 MB

  /* ── Initialization ── */
  init() {
    this.cacheElements();
    this.bindEvents();
  },

  cacheElements() {
    this.els = {
      // Upload
      dropZone: document.getElementById('dropZone'),
      fileInput: document.getElementById('fileInput'),
      uploadSection: document.getElementById('uploadSection'),

      // File info
      fileInfo: document.getElementById('fileInfo'),
      fileName: document.getElementById('fileName'),
      fileSize: document.getElementById('fileSize'),
      fileRemove: document.getElementById('fileRemove'),

      // Preview
      videoPreview: document.getElementById('videoPreview'),
      videoSource: document.getElementById('videoSource'),
      videoPlayer: document.getElementById('videoPlayer'),

      // Actions
      compressBtn: document.getElementById('compressBtn'),
      resetBtn: document.getElementById('resetBtn'),

      // Progress
      progressSection: document.getElementById('progressSection'),
      progressLabel: document.getElementById('progressLabel'),
      progressStatus: document.getElementById('progressStatus'),
      progressFill: document.getElementById('progressFill'),

      // Results
      resultsSection: document.getElementById('resultsSection'),
      resultJobId: document.getElementById('resultJobId'),

      // Stats
      statOriginalSize: document.getElementById('statOriginalSize'),
      statCompressedSize: document.getElementById('statCompressedSize'),
      statRatio: document.getElementById('statRatio'),
      statPsnr: document.getElementById('statPsnr'),
      statTime: document.getElementById('statTime'),

      // Video comparison
      originalVideo: document.getElementById('originalVideo'),
      decompressedVideo: document.getElementById('decompressedVideo'),
      decompressedSource: document.getElementById('decompressedSource'),

      // Download
      downloadCompressed: document.getElementById('downloadCompressed'),
      downloadDecompressed: document.getElementById('downloadDecompressed'),

      // Decompress latent
      latentInput: document.getElementById('latentInput'),
      latentBrowseBtn: document.getElementById('latentBrowseBtn'),
      latentFileName: document.getElementById('latentFileName'),
      decompressBtn: document.getElementById('decompressBtn'),
      decompressLatestBtn: document.getElementById('decompressLatestBtn'),
      decompressStatus: document.getElementById('decompressStatus'),

      // Toast
      toastContainer: document.getElementById('toastContainer'),

      // Body
      body: document.body,
    };
  },

  bindEvents() {
    const els = this.els;

    // Drop zone events
    els.dropZone.addEventListener('click', () => els.fileInput.click());
    els.dropZone.addEventListener('dragover', (e) => this.handleDragOver(e));
    els.dropZone.addEventListener('dragleave', (e) => this.handleDragLeave(e));
    els.dropZone.addEventListener('drop', (e) => this.handleDrop(e));
    els.fileInput.addEventListener('change', (e) => this.handleFileSelect(e));

    // File remove
    els.fileRemove.addEventListener('click', () => this.clearFile());

    // Compress button
    els.compressBtn.addEventListener('click', () => this.compressVideo());

    // Reset button
    els.resetBtn.addEventListener('click', () => this.resetAll());

    // Download buttons
  els.downloadCompressed.addEventListener('click', () => this.downloadCompressed());
  els.downloadDecompressed.addEventListener('click', () => this.downloadDecompressed());

  // Decompress latent .pt file
  els.latentBrowseBtn.addEventListener('click', () => els.latentInput.click());
  els.latentInput.addEventListener('change', (e) => this.handleLatentSelect(e));
  els.decompressLatestBtn.addEventListener('click', () => this.useLatestJob());
  els.decompressBtn.addEventListener('click', () => this.decompressLatent());

    // Global paste support
    document.addEventListener('paste', (e) => this.handlePaste(e));
  },

  /* ── Drag & Drop ── */
  handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    this.els.dropZone.classList.add('drag-over');
  },

  handleDragLeave(e) {
    e.preventDefault();
    e.stopPropagation();
    this.els.dropZone.classList.remove('drag-over');
  },

  handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    this.els.dropZone.classList.remove('drag-over');

    const files = e.dataTransfer.files;
    if (files.length > 0) {
      this.processFile(files[0]);
    }
  },

  handleFileSelect(e) {
    const files = e.target.files;
    if (files.length > 0) {
      this.processFile(files[0]);
    }
  },

  handlePaste(e) {
    const items = e.clipboardData.items;
    for (const item of items) {
      if (item.type.startsWith('video/')) {
        const file = item.getAsFile();
        if (file) {
          this.processFile(file);
          break;
        }
      }
    }
  },

  clearFile() {
    // Revoke object URL
    if (this.state.objectURL) {
      URL.revokeObjectURL(this.state.objectURL);
    }

    this.state.currentFile = null;
    this.state.objectURL = null;

    this.els.fileInfo.classList.add('hidden');
    this.els.videoPreview.classList.add('hidden');
    this.els.compressBtn.disabled = true;
    this.els.fileInput.value = '';
    this.els.dropZone.classList.remove('has-file');
  },

  /* ── File Processing ── */
  processFile(file) {
    // Validate file type
    if (!this.isValidFile(file)) {
      this.showToast('Invalid file type. Please upload a video file (.mp4, .avi, .mov, .mkv, .webm).', 'error');
      return;
    }

    // Clear previous file
    this.clearFile();

    this.state.currentFile = file;

    // Show file info
    this.showFileInfo(file);

    // Create preview
    this.showPreview(file);

    // Enable compress button
    this.els.compressBtn.disabled = false;

    // Add has-file state
    this.els.dropZone.classList.add('has-file');
  },

  isValidFile(file) {
    // Check MIME type
    if (this.ALLOWED_TYPES.includes(file.type)) {
      return true;
    }

    // Fallback: check extension
    const name = file.name.toLowerCase();
    return this.ALLOWED_EXTENSIONS.some(ext => name.endsWith(ext));
  },

  showFileInfo(file) {
    this.els.fileName.textContent = file.name;
    this.els.fileSize.textContent = this.formatSize(file.size);
    this.els.fileInfo.classList.remove('hidden');
  },

  showPreview(file) {
    const url = URL.createObjectURL(file);
    this.state.objectURL = url;

    this.els.videoSource.src = url;
    this.els.originalVideo.src = url;
    this.els.videoPlayer.load();
    this.els.videoPreview.classList.remove('hidden');
  },

  /* ── Compression ── */
  async compressVideo() {
    if (!this.state.currentFile || this.state.isProcessing) return;

    this.state.isProcessing = true;
    this.els.compressBtn.disabled = true;
    this.hideResults();

    // Show progress
    this.showProgress('Uploading video...', '0%');
    this.els.progressFill.style.width = '0%';

    const formData = new FormData();
    formData.append('file', this.state.currentFile);

    try {
      // Step 1: Upload + start background compression
      const response = await fetch(`${API_BASE}/api/compress`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        let errorMessage = `Server error (${response.status})`;
        try { const err = await response.json(); if (err.detail) errorMessage = err.detail; } catch (e) {}
        throw new Error(errorMessage);
      }

      const { job_id } = await response.json();
      this.state.jobId = job_id;

      // Step 2: Stream progress via SSE
      const eventSource = new EventSource(`${API_BASE}/api/compress/${job_id}/progress`);

      eventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.status === 'error') {
          this.hideProgress();
          this.els.compressBtn.disabled = false;
          this.state.isProcessing = false;
          this.showToast(data.text || 'Compression failed', 'error');
          eventSource.close();
          return;
        }
        this.updateProgress(data.text || 'Processing...', `${data.progress}%`);
        this.els.progressFill.style.width = `${data.progress}%`;

        if (data.status === 'completed') {
          eventSource.close();
          this.fetchJobResult(job_id);
        }
      };

      eventSource.onerror = () => {
        eventSource.close();
        this.hideProgress();
        this.els.compressBtn.disabled = false;
        this.state.isProcessing = false;
        this.showToast('Connection lost during compression', 'error');
      };

    } catch (error) {
      this.hideProgress();
      this.els.compressBtn.disabled = false;
      this.state.isProcessing = false;
      this.showToast(error.message || 'Compression failed.', 'error');
    }
  },

  async fetchJobResult(jobId) {
    try {
      const resp = await fetch(`${API_BASE}/api/jobs`);
      if (!resp.ok) throw new Error('Failed to fetch results');
      const allJobs = await resp.json();
      const job = allJobs.find(j => j.job_id === jobId);
      if (job && job.status === 'completed') {
        this.state.jobResult = job;
        this.state.jobId = job.job_id;
        await this.sleep(400);
        this.showResults(job);
      } else {
        throw new Error('Job result not found');
      }
    } catch (err) {
      this.hideProgress();
      this.els.compressBtn.disabled = false;
      this.state.isProcessing = false;
      this.showToast(err.message, 'error');
    }
  },

  showProgress(label, status) {
    this.els.progressLabel.textContent = label;
    this.els.progressStatus.textContent = status;
    this.els.progressSection.classList.remove('hidden');
  },

  updateProgress(label, status) {
    this.els.progressLabel.textContent = label;
    this.els.progressStatus.textContent = status;
  },

  hideProgress() {
    this.els.progressSection.classList.add('hidden');
  },

  hideResults() {
    this.els.resultsSection.classList.add('hidden');
  },

  /* ── Results Display ── */
  showResults(data) {
    this.hideProgress();
    this.state.isProcessing = false;

    // Set job ID
    if (data.job_id) {
      this.els.resultJobId.textContent = `Job ID: ${data.job_id}`;
    }

    // Update stats
    this.els.statOriginalSize.textContent = this.formatSize(data.original_size || 0);
    this.els.statCompressedSize.textContent = this.formatSize(data.compressed_size || 0);

    // Compression ratio
    const ratio = data.compression_ratio || (data.original_size && data.compressed_size
      ? (data.original_size / data.compressed_size).toFixed(2)
      : '—');
    this.els.statRatio.textContent = typeof ratio === 'number' ? `${ratio}x` : ratio;

    // PSNR
    if (data.psnr !== undefined && data.psnr !== null) {
      this.els.statPsnr.textContent = `${parseFloat(data.psnr).toFixed(2)} dB`;
    } else {
      this.els.statPsnr.textContent = '—';
    }

    // Processing time
    if (data.processing_time) {
      const time = parseFloat(data.processing_time);
      if (time >= 60) {
        this.els.statTime.textContent = `${(time / 60).toFixed(1)} min`;
      } else {
        this.els.statTime.textContent = `${time.toFixed(1)} s`;
      }
    } else {
      this.els.statTime.textContent = '—';
    }

    // Set decompressed video source
    if (data.decompressed_url) {
      this.els.decompressedSource.src = `${API_BASE}${data.decompressed_url}`;
      this.els.decompressedVideo.load();
    }

    // Update download button URLs
    if (data.job_id) {
      this.els.downloadCompressed.dataset.jobId = data.job_id;
      this.els.downloadDecompressed.dataset.jobId = data.job_id;
    }

    // Also set direct URLs if available
    if (data.compressed_url) {
      this.els.downloadCompressed.dataset.url = `${API_BASE}${data.compressed_url}`;
    }
    if (data.decompressed_url) {
      this.els.downloadDecompressed.dataset.url = `${API_BASE}${data.decompressed_url}`;
    }

    // Show results
    this.els.resultsSection.classList.remove('hidden');

    // Scroll to results
    this.els.resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

    this.showToast('Compression complete!', 'success');
  },

  /* ── Download Handlers ── */
  downloadCompressed() {
    const jobId = this.els.downloadCompressed.dataset.jobId;
    const directUrl = this.els.downloadCompressed.dataset.url;

    if (directUrl) {
      window.open(directUrl, '_blank');
    } else if (jobId) {
      window.open(`${API_BASE}/api/download/${jobId}/compressed`, '_blank');
    }
  },

  downloadDecompressed() {
    const jobId = this.els.downloadDecompressed.dataset.jobId;
    const directUrl = this.els.downloadDecompressed.dataset.url;

    if (directUrl) {
      window.open(directUrl, '_blank');
    } else if (jobId) {
      window.open(`${API_BASE}/api/download/${jobId}/video`, '_blank');
    }
  },

  /* ── Reset ── */
  resetAll() {
    // Clear uploaded file
    this.clearFile();

    // Reset state
    this.state.jobId = null;
    this.state.jobResult = null;
    this.state.isProcessing = false;

    // Hide results
    this.els.resultsSection.classList.add('hidden');

    // Clear decompressed video
    this.els.decompressedSource.removeAttribute('src');
    this.els.decompressedVideo.load();

    // Show upload section
    this.els.uploadSection.classList.remove('hidden');

    // Reset button
    this.els.compressBtn.disabled = true;

    // Clear download data attrs
    delete this.els.downloadCompressed.dataset.jobId;
    delete this.els.downloadCompressed.dataset.url;
    delete this.els.downloadDecompressed.dataset.jobId;
    delete this.els.downloadDecompressed.dataset.url;

    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });
  },

  /* ── Toast System ── */
  showToast(message, type = 'info') {
    const icons = {
      success: '✓',
      error: '✗',
      info: 'ℹ',
    };

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.innerHTML = `
      <span class="toast-icon">${icons[type] || ''}</span>
      <span class="toast-message">${this.escapeHtml(message)}</span>
      <button class="toast-close" aria-label="Close">&times;</button>
    `;

    // Close button handler
    toast.querySelector('.toast-close').addEventListener('click', () => {
      this.removeToast(toast);
    });

    // Auto-remove after 5 seconds (errors after 8)
    const duration = type === 'error' ? 8000 : 5000;
    toast._autoRemove = setTimeout(() => {
      this.removeToast(toast);
    }, duration);

    this.els.toastContainer.appendChild(toast);

    // Limit toasts: remove oldest if more than 3
    const toasts = this.els.toastContainer.querySelectorAll('.toast');
    if (toasts.length > 3) {
      this.removeToast(toasts[0]);
    }
  },

  removeToast(toast) {
    if (toast._removing) return;
    toast._removing = true;

    clearTimeout(toast._autoRemove);
    toast.classList.add('removing');

    setTimeout(() => {
      if (toast.parentNode) {
        toast.parentNode.removeChild(toast);
      }
    }, 300);
  },

  /* ── Utilities ── */
  formatSize(bytes) {
    if (!bytes || bytes === 0) return '0 B';
    const units = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(1024));
    const size = (bytes / Math.pow(1024, i)).toFixed(i > 0 ? 2 : 0);
    return `${size} ${units[i]}`;
  },

  /* ── Decompress Latent ── */
  handleLatentSelect(e) {
    const file = e.target.files[0];
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.pt')) {
      this.showToast('Only .pt latent files are accepted.', 'error');
      return;
    }
    this.state.latentFile = file;
    this.els.latentFileName.textContent = `${file.name} (${this.formatSize(file.size)})`;
    this.els.decompressBtn.disabled = false;
  },

  useLatestJob() {
    this.state.latentFile = null;
    this.els.latentFileName.textContent = '(latest compression job)';
    this.els.decompressBtn.disabled = false;
  },

  async decompressLatent() {
    const useFile = this.state.latentFile;

    this.els.decompressBtn.disabled = true;
    this.els.decompressStatus.textContent = 'Decompressing...';

    let resp;
    try {
      if (useFile) {
        const form = new FormData();
        form.append('file', useFile);
        resp = await fetch(`${API_BASE}/api/decompress`, { method: 'POST', body: form });
      } else {
        resp = await fetch(`${API_BASE}/api/decompress`, { method: 'POST' });
      }

      if (!resp.ok) {
        const err = await resp.json();
        throw new Error(err.detail || 'Decompression failed');
      }
      const data = await resp.json();

      this.els.decompressStatus.textContent = `Done in ${data.processing_time}s`;
      this.showToast('Decompression complete!', 'success');

      this.els.decompressedSource.src = `${API_BASE}${data.decompressed_url}`;
      this.els.decompressedVideo.load();
      this.els.resultsSection.classList.remove('hidden');
      this.els.downloadDecompressed.dataset.url = `${API_BASE}${data.decompressed_url}`;
      this.els.downloadDecompressed.disabled = false;

    } catch (err) {
      this.showToast(err.message, 'error');
      this.els.decompressStatus.textContent = 'Failed';
    } finally {
      this.els.decompressBtn.disabled = false;
    }
  },

  escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
  },

  sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
  },
};

/* ── Boot ── */
document.addEventListener('DOMContentLoaded', () => {
  App.init();
});
