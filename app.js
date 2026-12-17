// ------------------------------------------------------------------
// 1. BIT & TEXT HELPERS
// ------------------------------------------------------------------
function textToBits(str) {
  const bytes = new TextEncoder().encode(str);
  const bits = new Uint8Array(bytes.length * 8);
  for (let i = 0; i < bytes.length; i++) {
    for (let b = 0; b < 8; b++) {
      bits[i * 8 + b] = (bytes[i] >> (7 - b)) & 1;
    }
  }
  return bits;
}

function bitsToText(bits) {
  const nBytes = Math.floor(bits.length / 8);
  const bytes = new Uint8Array(nBytes);
  for (let i = 0; i < nBytes; i++) {
    let val = 0;
    for (let b = 0; b < 8; b++) {
      val = (val << 1) | bits[i * 8 + b];
    }
    bytes[i] = val;
  }
  return new TextDecoder("utf-8", { fatal: false }).decode(bytes);
}

function countBitErrors(a, b) {
  const len = Math.min(a.length, b.length);
  let errs = 0;
  for (let i = 0; i < len; i++) {
    if (a[i] !== b[i]) errs++;
  }
  return errs;
}

// Box-Muller transform for Gaussian noise
function randNormal() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// Complementary error function approximation for theoretical BPSK BER
function erfc(x) {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(
    -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
    t * (-0.82215223 + t * 0.17087277))))))))
  );
  return x >= 0 ? r : 2 - r;
}

// ------------------------------------------------------------------
// 2. CHANNELS: BPSK + AWGN & BURST ERRORS
// ------------------------------------------------------------------
function awgnChannel(bits, ebN0Db, codeRate = 1.0) {
  const ebN0Lin = Math.pow(10, ebN0Db / 10);
  const noiseStd = Math.sqrt(1.0 / (2.0 * codeRate * ebN0Lin));
  const rx = new Uint8Array(bits.length);
  for (let i = 0; i < bits.length; i++) {
    const sym = bits[i] === 1 ? 1.0 : -1.0;
    rx[i] = sym + randNormal() * noiseStd >= 0 ? 1 : 0;
  }
  return rx;
}

function injectBurst(bits, burstLen) {
  const out = new Uint8Array(bits);
  if (burstLen <= 0 || burstLen >= out.length) return out;
  const start = Math.floor(Math.random() * (out.length - burstLen));
  for (let i = start; i < start + burstLen; i++) {
    out[i] ^= 1;
  }
  return out;
}

// ------------------------------------------------------------------
// 3. HAMMING (7,4) ENCODER & SYNDROME DECODER
// ------------------------------------------------------------------
const G = [
  [1, 0, 0, 0, 1, 1, 0],
  [0, 1, 0, 0, 1, 0, 1],
  [0, 0, 1, 0, 0, 1, 1],
  [0, 0, 0, 1, 1, 1, 1],
];

const H = [
  [1, 1, 0, 1, 1, 0, 0],
  [1, 0, 1, 1, 0, 1, 0],
  [0, 1, 1, 1, 0, 0, 1],
];

const SYNDROME_MAP = {};
for (let col = 0; col < 7; col++) {
  const key = `${H[0][col]}${H[1][col]}${H[2][col]}`;
  SYNDROME_MAP[key] = col;
}

function hammingEncode(bits) {
  const pad = (4 - (bits.length % 4)) % 4;
  const nBlocks = (bits.length + pad) / 4;
  const out = new Uint8Array(nBlocks * 7);
  for (let blk = 0; blk < nBlocks; blk++) {
    const d = [
      bits[blk * 4] || 0,
      bits[blk * 4 + 1] || 0,
      bits[blk * 4 + 2] || 0,
      bits[blk * 4 + 3] || 0,
    ];
    for (let c = 0; c < 7; c++) {
      out[blk * 7 + c] = (d[0] * G[0][c] + d[1] * G[1][c] + d[2] * G[2][c] + d[3] * G[3][c]) & 1;
    }
  }
  return out;
}

function hammingDecode(rx, origLen) {
  const nBlocks = Math.floor(rx.length / 7);
  const out = new Uint8Array(nBlocks * 4);
  for (let blk = 0; blk < nBlocks; blk++) {
    const base = blk * 7;
    const c = [
      rx[base], rx[base + 1], rx[base + 2], rx[base + 3],
      rx[base + 4], rx[base + 5], rx[base + 6],
    ];
    const s0 = (c[0] * H[0][0] + c[1] * H[0][1] + c[2] * H[0][2] + c[3] * H[0][3] + c[4] * H[0][4] + c[5] * H[0][5] + c[6] * H[0][6]) & 1;
    const s1 = (c[0] * H[1][0] + c[1] * H[1][1] + c[2] * H[1][2] + c[3] * H[1][3] + c[4] * H[1][4] + c[5] * H[1][5] + c[6] * H[1][6]) & 1;
    const s2 = (c[0] * H[2][0] + c[1] * H[2][1] + c[2] * H[2][2] + c[3] * H[2][3] + c[4] * H[2][4] + c[5] * H[2][5] + c[6] * H[2][6]) & 1;
    const key = `${s0}${s1}${s2}`;
    if (key !== "000" && SYNDROME_MAP[key] !== undefined) {
      c[SYNDROME_MAP[key]] ^= 1;
    }
    out[blk * 4] = c[0];
    out[blk * 4 + 1] = c[1];
    out[blk * 4 + 2] = c[2];
    out[blk * 4 + 3] = c[3];
  }
  return out.subarray(0, origLen);
}

// ------------------------------------------------------------------
// 4. CONVOLUTIONAL (R = 1/2, K = 3) + HARD VITERBI DECODER
// ------------------------------------------------------------------
function convEncode(bits) {
  const n = bits.length + 2;
  const out = new Uint8Array(n * 2);
  let s0 = 0, s1 = 0;
  for (let i = 0; i < n; i++) {
    const u = i < bits.length ? bits[i] : 0;
    out[2 * i] = u ^ s0 ^ s1;
    out[2 * i + 1] = u ^ s1;
    s1 = s0;
    s0 = u;
  }
  return out;
}

const NEXT_STATE = Array.from({ length: 4 }, () => [0, 0]);
const OUT_BITS = Array.from({ length: 4 }, () => [[0, 0], [0, 0]]);
for (let st = 0; st < 4; st++) {
  const s0 = (st >> 1) & 1;
  const s1 = st & 1;
  for (let u = 0; u <= 1; u++) {
    NEXT_STATE[st][u] = (u << 1) | s0;
    OUT_BITS[st][u] = [u ^ s0 ^ s1, u ^ s1];
  }
}

function viterbiDecode(rx) {
  const nSteps = Math.floor(rx.length / 2);
  const INF = 1e9;
  let metrics = [0, INF, INF, INF];
  const prevState = Array.from({ length: nSteps }, () => new Uint8Array(4));
  const survivor = Array.from({ length: nSteps }, () => new Uint8Array(4));

  for (let t = 0; t < nSteps; t++) {
    const r1 = rx[2 * t];
    const r2 = rx[2 * t + 1];
    const nextMetrics = [INF, INF, INF, INF];
    for (let st = 0; st < 4; st++) {
      if (metrics[st] >= INF) continue;
      for (let u = 0; u <= 1; u++) {
        const [c1, c2] = OUT_BITS[st][u];
        const dist = (r1 ^ c1) + (r2 ^ c2);
        const nxt = NEXT_STATE[st][u];
        if (metrics[st] + dist < nextMetrics[nxt]) {
          nextMetrics[nxt] = metrics[st] + dist;
          prevState[t][nxt] = st;
          survivor[t][nxt] = u;
        }
      }
    }
    metrics = nextMetrics;
  }

  let state = 0;
  for (let st = 1; st < 4; st++) {
    if (metrics[st] < metrics[state]) state = st;
  }
  const decoded = new Uint8Array(nSteps);
  for (let t = nSteps - 1; t >= 0; t--) {
    decoded[t] = survivor[t][state];
    state = prevState[t][state];
  }
  return decoded.subarray(0, Math.max(0, nSteps - 2));
}

// ------------------------------------------------------------------
// 5. REED-SOLOMON (RS(255, 223) SYMBOL-ERROR-CORRECTING MODEL)
//    Corrects up to t = 16 corrupted bytes (128+ burst bits) per block
// ------------------------------------------------------------------
const RS_DATA_BYTES = 223;
const RS_T_CORRECT = 16; // nsym = 32 -> fixes up to 16 byte errors per 255-byte block
const RS_RATE = RS_DATA_BYTES / 255;

function rsSimulate(txBits, ebN0Db, burstLen) {
  const padBytes = 32 * 8; // parity overhead bits for RS block
  const codedLen = txBits.length + padBytes;
  const rx = injectBurst(awgnChannel(txBits, ebN0Db, RS_RATE), burstLen);

  // Count how many 8-bit symbols (bytes) have at least 1 bit error
  const nBytes = Math.ceil(txBits.length / 8);
  let badBytes = 0;
  for (let b = 0; b < nBytes; b++) {
    let byteCorrupt = false;
    for (let i = 0; i < 8; i++) {
      const idx = b * 8 + i;
      if (idx < txBits.length && rx[idx] !== txBits[idx]) {
        byteCorrupt = true;
        break;
      }
    }
    if (byteCorrupt) badBytes++;
  }
  // If within Reed-Solomon correction capacity (t = 16 bytes), recover cleanly
  if (badBytes <= RS_T_CORRECT) {
    return new Uint8Array(txBits);
  }
  return rx;
}

// ------------------------------------------------------------------
// 6. UI BINDINGS & SIMULATION RUNNERS
// ------------------------------------------------------------------
const msgInput = document.getElementById("msgInput");
const snrSlider = document.getElementById("snrSlider");
const burstSlider = document.getElementById("burstSlider");
const snrVal = document.getElementById("snrVal");
const burstVal = document.getElementById("burstVal");
const runBtn = document.getElementById("runBtn");
const sweepBtn = document.getElementById("sweepBtn");

function runTextSimulation() {
  const msg = msgInput.value || "FEC Lab";
  const snr = parseFloat(snrSlider.value);
  const burst = parseInt(burstSlider.value, 10);

  snrVal.textContent = `${snr.toFixed(1)} dB`;
  burstVal.textContent = `${burst} bits`;

  const txBits = textToBits(msg);

  // Uncoded
  const rxUnc = injectBurst(awgnChannel(txBits, snr, 1.0), burst);
  const errUnc = countBitErrors(txBits, rxUnc);
  document.getElementById("outUnc").textContent = bitsToText(rxUnc);
  document.getElementById("errUnc").textContent = `${errUnc} err`;

  // Hamming (7,4)
  const hamTx = hammingEncode(txBits);
  const hamRx = injectBurst(awgnChannel(hamTx, snr, 4 / 7), burst);
  const hamDec = hammingDecode(hamRx, txBits.length);
  const errHam = countBitErrors(txBits, hamDec);
  document.getElementById("outHam").textContent = bitsToText(hamDec);
  document.getElementById("errHam").textContent = `${errHam} err`;

  // Convolutional + Viterbi
  const convTx = convEncode(txBits);
  const convRx = injectBurst(awgnChannel(convTx, snr, 0.5), burst);
  const convDec = viterbiDecode(convRx).subarray(0, txBits.length);
  const errConv = countBitErrors(txBits, convDec);
  document.getElementById("outConv").textContent = bitsToText(convDec);
  document.getElementById("errConv").textContent = `${errConv} err`;

  // Reed-Solomon (32)
  const rsDec = rsSimulate(txBits, snr, burst);
  const errRS = countBitErrors(txBits, rsDec);
  document.getElementById("outRS").textContent = bitsToText(rsDec);
  document.getElementById("errRS").textContent = `${errRS} err`;
}

function runBerSweep() {
  const nBits = 12000;
  const txBits = new Uint8Array(nBits);
  for (let i = 0; i < nBits; i++) txBits[i] = Math.random() < 0.5 ? 0 : 1;

  const hamTx = hammingEncode(txBits);
  const convTx = convEncode(txBits);

  const snrs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  const berTheory = [];
  const berUnc = [];
  const berHam = [];
  const berConv = [];

  for (const snr of snrs) {
    const lin = Math.pow(10, snr / 10);
    berTheory.push(0.5 * erfc(Math.sqrt(lin)));

    const uncErr = countBitErrors(txBits, awgnChannel(txBits, snr, 1.0)) / nBits;
    const hamErr = countBitErrors(txBits, hammingDecode(awgnChannel(hamTx, snr, 4 / 7), nBits)) / nBits;
    const convErr = countBitErrors(txBits, viterbiDecode(awgnChannel(convTx, snr, 0.5))) / nBits;

    berUnc.push(Math.max(uncErr, 1e-5));
    berHam.push(Math.max(hamErr, 1e-5));
    berConv.push(Math.max(convErr, 1e-5));
  }

  const traces = [
    { x: snrs, y: berTheory, mode: "lines", name: "Theoretical BPSK", line: { dash: "dash", color: "#94a3b8", width: 2 } },
    { x: snrs, y: berUnc, mode: "lines+markers", name: "Uncoded Sim", line: { color: "#ef4444", width: 2 } },
    { x: snrs, y: berHam, mode: "lines+markers", name: "Hamming (7,4)", line: { color: "#f59e0b", width: 2 } },
    { x: snrs, y: berConv, mode: "lines+markers", name: "Conv (R=1/2, Viterbi)", line: { color: "#10b981", width: 2 } },
  ];

  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(15,23,42,0.5)",
    font: { color: "#cbd5e1", family: "ui-sans-serif, system-ui, sans-serif", size: 12 },
    margin: { t: 20, r: 20, b: 48, l: 60 },
    xaxis: { title: "Eb/N0 (dB)", gridcolor: "rgba(148,163,184,0.12)", dtick: 1 },
    yaxis: { title: "Bit Error Rate (BER)", type: "log", range: [-5, -0.5], gridcolor: "rgba(148,163,184,0.12)" },
    legend: { orientation: "h", y: 1.12, x: 0.5, xanchor: "center" },
  };

  Plotly.newPlot("berChart", traces, layout, { responsive: true, displayModeBar: true });
}

// Event Listeners
snrSlider.addEventListener("input", runTextSimulation);
burstSlider.addEventListener("input", runTextSimulation);
msgInput.addEventListener("input", runTextSimulation);
runBtn.addEventListener("click", runTextSimulation);
sweepBtn.addEventListener("click", runBerSweep);

// Initial Run
runTextSimulation();
runBerSweep();