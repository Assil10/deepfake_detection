const cfg = window.APP_CONFIG || {};
const MAX_UPLOAD_BYTES = (cfg.maxUploadMb || 25) * 1024 * 1024;
const UNCERTAIN_LOW = cfg.uncertainLow ?? 0.35;
const UNCERTAIN_HIGH = cfg.uncertainHigh ?? 0.65;

const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const dropIdle = document.getElementById('dropIdle');
const dropPreview = document.getElementById('dropPreview');
const previewImage = document.getElementById('previewImage');
const previewName = document.getElementById('previewName');
const previewMeta = document.getElementById('previewMeta');
const changeImageBtn = document.getElementById('changeImageBtn');
const analyzeBtn = document.getElementById('analyzeBtn');
const clearBtn = document.getElementById('clearBtn');
const statusEl = document.getElementById('status');
const modelSelect = document.getElementById('modelSelect');
const modelScope = document.getElementById('modelScope');

const resultTitle = document.getElementById('resultTitle');
const bandBadge = document.getElementById('bandBadge');
const emptyResult = document.getElementById('emptyResult');
const resultBody = document.getElementById('resultBody');
const verdictValue = document.getElementById('verdictValue');
const confidenceValue = document.getElementById('confidenceValue');
const confidenceCaption = document.getElementById('confidenceCaption');
const meterFill = document.getElementById('meterFill');
const fakePct = document.getElementById('fakePct');
const realPct = document.getElementById('realPct');
const fakeBar = document.getElementById('fakeBar');
const realBar = document.getElementById('realBar');
const detailModel = document.getElementById('detailModel');
const detailVersion = document.getElementById('detailVersion');
const detailLatency = document.getElementById('detailLatency');
const detailDevice = document.getElementById('detailDevice');
const detailFile = document.getElementById('detailFile');
const detailSize = document.getElementById('detailSize');
const uncertainCallout = document.getElementById('uncertainCallout');
const disclaimer = document.getElementById('disclaimer');

let selectedFile = null;
let previewUrl = null;
let models = [];

function fmtPct(v) { return `${(v * 100).toFixed(1)}%`; }
function fmtBytes(bytes) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
function setStatus(msg, isError = false) {
  statusEl.textContent = msg;
  statusEl.classList.toggle('error', !!isError);
}
function setBusy(busy) {
  analyzeBtn.disabled = busy || !selectedFile;
  analyzeBtn.querySelector('.btn-label').textContent = busy ? 'Analyzing…' : 'Analyze image';
  dropzone.classList.toggle('is-scanning', busy);
}

function updateModelScope() {
  const m = models.find(x => x.id === modelSelect.value);
  modelScope.textContent = m ? m.scope : '';
}

function clearPreview() {
  if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
  previewImage.removeAttribute('src');
  dropPreview.hidden = true;
  dropIdle.hidden = false;
  dropzone.classList.remove('has-image');
}

function resetResult() {
  resultTitle.textContent = 'No image analyzed yet';
  bandBadge.textContent = 'Waiting';
  bandBadge.className = 'band-badge idle';
  emptyResult.hidden = false;
  resultBody.hidden = true;
  meterFill.style.width = '0%';
  fakeBar.style.width = '0%';
  realBar.style.width = '0%';
  uncertainCallout.hidden = true;
}

function clearAll() {
  selectedFile = null;
  fileInput.value = '';
  clearPreview();
  resetResult();
  analyzeBtn.disabled = true;
  setStatus('Choose an image to begin.');
}

function pickFile(file) {
  if (!file) return;
  const okType = ['image/jpeg','image/png','image/webp','image/bmp'].includes(file.type) || /\.(jpe?g|png|webp|bmp)$/i.test(file.name);
  if (!okType) { setStatus('Unsupported file type. Use JPG, PNG, WEBP, or BMP.', true); return; }
  if (file.size > MAX_UPLOAD_BYTES) { setStatus(`Image is too large. Maximum size is ${cfg.maxUploadMb || 25} MB.`, true); return; }

  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  previewName.textContent = file.name;
  previewMeta.textContent = `${fmtBytes(file.size)} · Ready to analyze`;
  dropIdle.hidden = true;
  dropPreview.hidden = false;
  dropzone.classList.add('has-image');
  analyzeBtn.disabled = false;
  setStatus('Image ready. Click “Analyze image”.');
}

function renderResult(data) {
  const isFake = data.decision === 'fake';
  const uncertain = !!data.uncertain;
  const fake = data.fake_probability;
  const real = data.real_probability;

  resultTitle.textContent = isFake ? 'Likely AI-generated' : 'Likely real';
  verdictValue.textContent = data.label;
  verdictValue.className = `verdict-value ${isFake ? 'fake' : 'real'}`;
  confidenceValue.textContent = fmtPct(data.confidence);
  confidenceCaption.textContent = uncertain
    ? `confidence · uncertain band ${Math.round(UNCERTAIN_LOW*100)}–${Math.round(UNCERTAIN_HIGH*100)}%`
    : `confidence · threshold ${Math.round((data.threshold || 0.5)*100)}%`;

  bandBadge.textContent = uncertain ? 'Uncertain' : (isFake ? 'AI-generated' : 'Real');
  bandBadge.className = `band-badge ${uncertain ? 'uncertain' : (isFake ? 'fake' : 'real')}`;

  meterFill.style.width = `${(fake * 100).toFixed(2)}%`;
  fakePct.textContent = fmtPct(fake);
  realPct.textContent = fmtPct(real);
  fakeBar.style.width = `${(fake * 100).toFixed(2)}%`;
  realBar.style.width = `${(real * 100).toFixed(2)}%`;

  detailModel.textContent = data.model?.name || '—';
  detailVersion.textContent = data.model?.version ? `${data.model.version}${data.model.recommended ? ' · recommended' : ''}` : '—';
  detailLatency.textContent = typeof data.latency_ms === 'number' ? `${data.latency_ms.toFixed(1)} ms` : '—';
  detailDevice.textContent = (data.device || '—').toUpperCase();
  detailFile.textContent = data.filename || '—';
  detailSize.textContent = `${data.width} × ${data.height} · ${fmtBytes(data.file_size_bytes || 0)}`;

  uncertainCallout.hidden = !uncertain;
  if (data.disclaimer) disclaimer.textContent = data.disclaimer;
  if (data.model?.scope) modelScope.textContent = data.model.scope;

  emptyResult.hidden = true;
  resultBody.hidden = false;
}

async function analyze() {
  if (!selectedFile) { setStatus('Choose an image first.', true); return; }
  setBusy(true);
  setStatus('Analyzing image…');

  const form = new FormData();
  form.append('file', selectedFile);
  form.append('model_id', modelSelect.value);

  try {
    const resp = await fetch('/api/predict', { method: 'POST', body: form });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || 'The image could not be analyzed.');
    renderResult(data);
    setStatus(`Analysis complete in ${data.latency_ms?.toFixed?.(1) ?? '—'} ms.`);
  } catch (err) {
    setStatus(err.message || 'Something went wrong while analyzing the image.', true);
  } finally {
    setBusy(false);
  }
}

async function loadModels() {
  try {
    const resp = await fetch('/api/models');
    if (!resp.ok) return;
    const data = await resp.json();
    models = data.models || [];
    if (models.length) {
      modelSelect.innerHTML = '';
      for (const m of models) {
        const opt = document.createElement('option');
        opt.value = m.id;
        opt.textContent = `${m.name}${m.recommended ? ' (Recommended)' : ''}`;
        if (m.id === data.default_model_id) opt.selected = true;
        modelSelect.appendChild(opt);
      }
      updateModelScope();
    }
  } catch (_) { /* template fallback is fine */ }
}

dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('is-dragging'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('is-dragging'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('is-dragging');
  const file = e.dataTransfer.files?.[0];
  if (file) pickFile(file);
});
fileInput.addEventListener('change', () => { const f = fileInput.files?.[0]; if (f) pickFile(f); });
changeImageBtn.addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); fileInput.click(); });
analyzeBtn.addEventListener('click', analyze);
clearBtn.addEventListener('click', clearAll);
modelSelect.addEventListener('change', () => { updateModelScope(); setStatus('Model changed. Analyze again to use the selected model.'); });

loadModels();
resetResult();
