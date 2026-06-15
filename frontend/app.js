// frontend/app.js — Sign Lingo ASL detection

// ── CONFIG ────────────────────────────────────────────────────────────────
const API_BASE         = "http://localhost:5000";
const CAPTURE_INTERVAL = 200;
const HOLD_FRAMES      = 15;
const CONF_THRESHOLD   = 0.80;
const SMOOTHING_WINDOW = 5;
const MP_VERSION       = "0.4.1646424915";

// MediaPipe 21-landmark hand skeleton
const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [0,9],[9,10],[10,11],[11,12],
  [0,13],[13,14],[14,15],[15,16],
  [0,17],[17,18],[18,19],[19,20],
  [5,9],[9,13],[13,17],[0,17]
];
const FINGER_TIPS = new Set([4, 8, 12, 16, 20]);
// ──────────────────────────────────────────────────────────────────────────

// ── DOM refs ─────────────────────────────────────────────────────────────
const video         = document.getElementById("video");
const canvas        = document.getElementById("canvas");
const ctx           = canvas.getContext("2d");

const statusDot     = document.getElementById("statusDot");
const statusText    = document.getElementById("statusText");

const hudLetter     = document.getElementById("hudLetter");
const hudConf       = document.getElementById("hudConf");
const holdBar       = document.getElementById("holdBar");
const noHand        = document.getElementById("noHand");

const bigLetter     = document.getElementById("bigLetter");
const signName      = document.getElementById("signName");
const confValue     = document.getElementById("confValue");
const confFill      = document.getElementById("confFill");
const topPreds      = document.getElementById("topPreds");

const sentenceText  = document.getElementById("sentenceText");
const charCount     = document.getElementById("charCount");

const fpsDisplay    = document.getElementById("fpsDisplay");
const footerApi     = document.getElementById("footerApi");
const footerFps     = document.getElementById("footerFps");
const footerClasses = document.getElementById("footerClasses");

const btnToggle     = document.getElementById("btnToggle");
const btnClear      = document.getElementById("btnClear");
const btnSpeak      = document.getElementById("btnSpeak");
const btnBack       = document.getElementById("btnBack");
const btnSpace      = document.getElementById("btnSpace");
const btnStart      = document.getElementById("btnStart");
const startOverlay  = document.getElementById("startOverlay");
// ──────────────────────────────────────────────────────────────────────────

// ── State ─────────────────────────────────────────────────────────────────
let sentence         = "";
let lastAdded        = null;
let holdCounter      = 0;
let currentSmoothed  = null;
let predBuffer       = [];
let isRunning        = false;
let captureTimer     = null;
let apiConnected     = false;
let frameCount       = 0;
let lastFpsTime      = Date.now();

// MediaPipe state
let handsModel       = null;
let currentLandmarks = null;
let handsSending     = false;
let handsSendTimer   = null;   // safety timeout so handsSending never gets stuck
// ──────────────────────────────────────────────────────────────────────────


// ── 1. API CHECK ──────────────────────────────────────────────────────────

async function checkApi() {
  try {
    const res  = await fetch(`${API_BASE}/`, { signal: AbortSignal.timeout(3000) });
    const data = await res.json();
    apiConnected = true;
    statusDot.className        = "status-dot connected";
    statusText.textContent     = "API connected";
    footerApi.textContent      = "API connected";
    footerClasses.textContent  = `${data.classes} classes`;
  } catch {
    apiConnected = false;
    statusDot.className        = "status-dot disconnected";
    statusText.textContent     = "API offline";
    footerApi.textContent      = "API disconnected — start Flask server";
  }
}


// ── 2. MEDIAPIPE HANDS ───────────────────────────────────────────────────

async function initMediaPipe() {
  if (typeof Hands === "undefined") {
    console.warn("MediaPipe Hands script not found — landmark overlay disabled");
    return;
  }

  handsModel = new Hands({
    locateFile: file => `https://cdn.jsdelivr.net/npm/@mediapipe/hands@${MP_VERSION}/${file}`
  });

  handsModel.setOptions({
    maxNumHands: 1,
    modelComplexity: 1,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5
  });

  handsModel.onResults(results => {
    clearTimeout(handsSendTimer);
    handsSending     = false;
    currentLandmarks = results.multiHandLandmarks?.[0] || null;
  });

  // Preload WASM now so the first send() is instant
  try {
    await handsModel.initialize();
    console.log("MediaPipe Hands ready");
  } catch (err) {
    console.warn("MediaPipe init failed — landmarks disabled:", err);
    handsModel = null;
  }
}

function drawHandLandmarks(lm, w, h) {
  ctx.save();
  ctx.lineCap  = "round";
  ctx.lineJoin = "round";

  // Bone connections
  ctx.strokeStyle = "rgba(0, 230, 170, 0.9)";
  ctx.lineWidth   = 3;
  for (const [i, j] of HAND_CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(lm[i].x * w, lm[i].y * h);
    ctx.lineTo(lm[j].x * w, lm[j].y * h);
    ctx.stroke();
  }

  // Joint dots — draw outline then fill
  for (let i = 0; i < lm.length; i++) {
    const x  = lm[i].x * w;
    const y  = lm[i].y * h;
    const r  = FINGER_TIPS.has(i) ? 8 : 5;
    const fg = FINGER_TIPS.has(i) ? "#FFF4B0" : "#00E6AA";

    // Dark border so dots show on any background
    ctx.beginPath();
    ctx.arc(x, y, r + 1.5, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(0,0,0,0.55)";
    ctx.fill();

    // Coloured fill
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = fg;
    ctx.fill();
  }

  ctx.restore();
}


// ── 3. WEBCAM ─────────────────────────────────────────────────────────────

async function startWebcam() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }
    });
    video.srcObject = stream;
    video.addEventListener("loadedmetadata", () => {
      canvas.width  = video.videoWidth  || 640;
      canvas.height = video.videoHeight || 480;
      startCapture();
    });
  } catch {
    statusText.textContent = "Camera access denied";
    statusDot.className    = "status-dot disconnected";
    noHand.textContent     = "Camera access denied — please allow camera access and refresh";
    noHand.classList.add("visible");
    startOverlay.classList.remove("hidden");
  }
}


// ── 4. RENDER + CAPTURE LOOP ─────────────────────────────────────────────

function startCapture() {
  if (captureTimer) clearInterval(captureTimer);
  captureTimer = setInterval(captureAndPredict, CAPTURE_INTERVAL);
  renderLoop();
}

function renderLoop() {
  if (video.readyState >= 2 && video.currentTime > 0) {
    ctx.save();
    ctx.translate(canvas.width, 0);
    ctx.scale(-1, 1);

    // Mirrored video frame
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    // Landmarks drawn inside the same mirror transform — coords align automatically
    if (currentLandmarks) {
      drawHandLandmarks(currentLandmarks, canvas.width, canvas.height);
    }

    ctx.restore();

    // Feed frame to MediaPipe; handsSendTimer resets the flag if no callback in 1.5s
    if (handsModel && !handsSending) {
      handsSending = true;
      clearTimeout(handsSendTimer);
      handsSendTimer = setTimeout(() => { handsSending = false; }, 1500);
      handsModel.send({ image: video }).catch(() => {
        clearTimeout(handsSendTimer);
        handsSending = false;
      });
    }
  }

  // FPS counter
  frameCount++;
  const now = Date.now();
  if (now - lastFpsTime >= 1000) {
    const fps = Math.round(frameCount * 1000 / (now - lastFpsTime));
    fpsDisplay.textContent = `${fps} fps`;
    footerFps.textContent  = `${fps} fps`;
    frameCount  = 0;
    lastFpsTime = now;
  }

  requestAnimationFrame(renderLoop);
}


// ── 5. PREDICTION (fast landmark path + image fallback) ───────────────────

// Same normalization as backend normalize_landmarks() — must stay identical.
function normalizeLandmarks(landmarks) {
  const coords   = landmarks.map(lm => [lm.x, lm.y, lm.z]);
  const [wx, wy, wz] = coords[0];
  const centered = coords.map(([x, y, z]) => [x - wx, y - wy, z - wz]);
  let maxDist = 0;
  for (const [x, y, z] of centered) {
    const d = Math.sqrt(x * x + y * y + z * z);
    if (d > maxDist) maxDist = d;
  }
  const norm = maxDist > 0
    ? centered.map(([x, y, z]) => [x / maxDist, y / maxDist, z / maxDist])
    : centered;
  return norm.flat();
}

async function captureAndPredict() {
  if (!isRunning || !apiConnected) return;
  if (video.readyState < 2) return;

  // When MediaPipe JS is loaded but no hand visible, skip the round-trip entirely.
  if (handsModel && !currentLandmarks) {
    handlePrediction({ hand_found: false });
    return;
  }

  // Fast path: landmarks already extracted client-side — send 63 floats, not a JPEG.
  if (currentLandmarks) {
    try {
      const res = await fetch(`${API_BASE}/predict_landmarks`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ landmarks: normalizeLandmarks(currentLandmarks) }),
        signal: AbortSignal.timeout(2000)
      });
      handlePrediction(await res.json());
    } catch (err) {
      if (err.name !== "AbortError") console.warn("Predict error:", err.message);
    }
    return;
  }

  // Fallback: send full JPEG when MediaPipe JS hasn't loaded yet.
  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: canvas.toDataURL("image/jpeg", 0.8) }),
      signal: AbortSignal.timeout(2000)
    });
    handlePrediction(await res.json());
  } catch (err) {
    if (err.name !== "AbortError") console.warn("Predict error:", err.message);
  }
}


// ── 6. PREDICTION HANDLER ─────────────────────────────────────────────────

function handlePrediction(data) {
  if (!data.hand_found) {
    noHand.classList.add("visible");
    hudLetter.textContent = "—";
    hudConf.textContent   = "";
    bigLetter.textContent = "—";
    signName.textContent  = "Show your hand to begin";
    updateConf(0);
    renderTopPreds({});
    predBuffer      = [];
    holdCounter     = 0;
    currentSmoothed = null;
    holdBar.style.width = "0%";
    return;
  }

  noHand.classList.remove("visible");

  const letter     = data.letter;
  const confidence = data.confidence;
  const allProbs   = data.all_probs || {};

  if (confidence >= CONF_THRESHOLD) {
    predBuffer.push(letter);
    if (predBuffer.length > SMOOTHING_WINDOW) predBuffer.shift();
  }

  let smoothed = null;
  if (predBuffer.length >= 2) {
    const freq = {};
    predBuffer.forEach(l => { freq[l] = (freq[l] || 0) + 1; });
    smoothed = Object.entries(freq).sort((a, b) => b[1] - a[1])[0][0];
  }

  if (smoothed && confidence >= CONF_THRESHOLD) {
    hudLetter.textContent = smoothed;
    hudConf.textContent   = `${(confidence * 100).toFixed(1)}%`;
    bigLetter.textContent = smoothed;
    signName.textContent  = getSignName(smoothed);
  } else {
    hudLetter.textContent = "...";
    hudConf.textContent   = "";
    bigLetter.textContent = "...";
    signName.textContent  = "Hold still...";
  }

  updateConf(confidence);
  renderTopPreds(allProbs);

  if (smoothed && smoothed === currentSmoothed) {
    holdCounter = Math.min(holdCounter + 1, HOLD_FRAMES);
  } else {
    holdCounter     = 0;
    currentSmoothed = smoothed;
  }

  holdBar.style.width = `${(holdCounter / HOLD_FRAMES) * 100}%`;

  if (holdCounter >= HOLD_FRAMES && smoothed && smoothed !== lastAdded) {
    addToSentence(smoothed === "space" ? " " : smoothed);
    lastAdded   = smoothed;
    holdCounter = 0;
    bigLetter.classList.add("pulse");
    setTimeout(() => bigLetter.classList.remove("pulse"), 300);
  }
}


// ── 7. UI HELPERS ─────────────────────────────────────────────────────────

function updateConf(confidence) {
  const pct = Math.round(confidence * 100);
  confValue.textContent = `${pct}%`;
  confFill.style.width  = `${pct}%`;
  confFill.className    = "conf-fill " + (
    confidence >= 0.90 ? "high" :
    confidence >= 0.70 ? "medium" : "low"
  );
}

function renderTopPreds(allProbs) {
  const sorted = Object.entries(allProbs).sort((a, b) => b[1] - a[1]).slice(0, 5);

  if (!sorted.length) {
    topPreds.innerHTML = `
      <div class="top-pred-row">
        <span class="top-pred-letter" style="color:var(--mauve)">—</span>
        <div class="top-pred-track"><div class="top-pred-fill" style="width:0%"></div></div>
        <span class="top-pred-pct">—</span>
      </div>`;
    return;
  }

  topPreds.innerHTML = sorted.map(([label, prob], i) => {
    const pct    = Math.round(prob * 100);
    const color  = i === 0 ? "var(--teal-deep)" : "var(--mauve)";
    const opaque = i === 0 ? "1" : "0.35";
    return `
      <div class="top-pred-row">
        <span class="top-pred-letter" style="color:${color}">${label}</span>
        <div class="top-pred-track">
          <div class="top-pred-fill" style="width:${pct}%; opacity:${opaque}"></div>
        </div>
        <span class="top-pred-pct">${pct}%</span>
      </div>`;
  }).join("");
}

function getSignName(letter) {
  const names = { space: "Space character", del: "Delete", nothing: "No sign" };
  return names[letter] || `Letter ${letter}`;
}


// ── 8. SENTENCE BUILDER ───────────────────────────────────────────────────

function addToSentence(char) {
  sentence += char;
  updateSentenceDisplay();
}

function updateSentenceDisplay() {
  sentenceText.textContent = sentence;
  charCount.textContent    = `${sentence.length} char${sentence.length !== 1 ? "s" : ""}`;
}


// ── 9. BUTTON EVENTS ──────────────────────────────────────────────────────

btnStart.addEventListener("click", async () => {
  startOverlay.classList.add("hidden");
  isRunning = true;
  btnToggle.textContent = "⏸ Pause";
  await initMediaPipe();   // preloads WASM before first frame
  await startWebcam();
});

btnClear.addEventListener("click", () => {
  sentence  = "";
  lastAdded = null;
  updateSentenceDisplay();
});

btnBack.addEventListener("click", () => {
  sentence  = sentence.slice(0, -1);
  lastAdded = null;
  updateSentenceDisplay();
});

btnSpace.addEventListener("click", () => {
  sentence  += " ";
  lastAdded  = null;
  updateSentenceDisplay();
});

btnSpeak.addEventListener("click", speakSentence);

btnToggle.addEventListener("click", () => {
  isRunning = !isRunning;
  btnToggle.textContent = isRunning ? "⏸ Pause" : "▶ Resume";
});


// ── 10. TEXT TO SPEECH ────────────────────────────────────────────────────

function speakSentence() {
  const text = sentence.trim();
  if (!text) return;
  window.speechSynthesis.cancel();
  const utterance  = new SpeechSynthesisUtterance(text);
  utterance.lang   = "en-US";
  utterance.rate   = 0.9;
  utterance.pitch  = 1.0;
  utterance.volume = 1.0;
  const voices = window.speechSynthesis.getVoices();
  const preferred = voices.find(v =>
    v.lang === "en-US" && (v.name.includes("Samantha") || v.name.includes("Google"))
  );
  if (preferred) utterance.voice = preferred;
  window.speechSynthesis.speak(utterance);
}

window.speechSynthesis.onvoiceschanged = () => window.speechSynthesis.getVoices();


// ── 11. KEYBOARD SHORTCUTS ────────────────────────────────────────────────

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  switch (e.key) {
    case " ":
      e.preventDefault();
      sentence  += " ";
      lastAdded  = null;
      updateSentenceDisplay();
      break;
    case "Backspace":
      e.preventDefault();
      sentence  = sentence.slice(0, -1);
      lastAdded = null;
      updateSentenceDisplay();
      break;
    case "Enter":
      e.preventDefault();
      speakSentence();
      break;
    case "Escape":
      sentence  = "";
      lastAdded = null;
      updateSentenceDisplay();
      break;
    case "p":
    case "P":
      btnToggle.click();
      break;
  }
});


// ── 12. INIT ──────────────────────────────────────────────────────────────

async function init() {
  await checkApi();
  setInterval(checkApi, 10000);
  // Webcam and MediaPipe start only on Start button click
}

init();
