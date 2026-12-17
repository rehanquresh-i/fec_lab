import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc
from reedsolo import RSCodec, ReedSolomonError

# ------------------------------------------------------------------
# 1. HAMMING (7,4) (From Phase 1)
# ------------------------------------------------------------------
G = np.array([
    [1, 0, 0, 0,  1, 1, 0],
    [0, 1, 0, 0,  1, 0, 1],
    [0, 0, 1, 0,  0, 1, 1],
    [0, 0, 0, 1,  1, 1, 1],
], dtype=np.uint8)

H = np.array([
    [1, 1, 0, 1,  1, 0, 0],
    [1, 0, 1, 1,  0, 1, 0],
    [0, 1, 1, 1,  0, 0, 1],
], dtype=np.uint8)

SYNDROME_TABLE = {tuple(H[:, i]): i for i in range(7)}

def hamming_encode(bits: np.ndarray) -> np.ndarray:
    pad_len = (-len(bits)) % 4
    if pad_len:
        bits = np.concatenate([bits, np.zeros(pad_len, dtype=np.uint8)])
    return ((bits.reshape(-1, 4) @ G) % 2).flatten().astype(np.uint8)

def hamming_decode(rx_bits: np.ndarray) -> np.ndarray:
    blocks = rx_bits.reshape(-1, 7).copy()
    syndromes = (blocks @ H.T) % 2
    for i, syn in enumerate(syndromes):
        key = tuple(syn)
        if key != (0, 0, 0) and key in SYNDROME_TABLE:
            blocks[i, SYNDROME_TABLE[key]] ^= 1
    return blocks[:, :4].flatten()


# ------------------------------------------------------------------
# 2. CONVOLUTIONAL CODE (R = 1/2, K = 3) + HARD VITERBI DECODER
#    Generators: g1 = 111 (7 octal), g2 = 101 (5 octal)
# ------------------------------------------------------------------
def conv_encode(bits: np.ndarray) -> np.ndarray:
    """Rate 1/2, constraint length K=3 convolutional encoder with 2 flush bits."""
    padded = np.concatenate([bits, np.zeros(2, dtype=np.uint8)])
    s0, s1 = 0, 0
    out = np.empty(len(padded) * 2, dtype=np.uint8)

    for i, u in enumerate(padded):
        u_int = int(u)
        c1 = u_int ^ s0 ^ s1   # g1 = (1, 1, 1)
        c2 = u_int ^ s1        # g2 = (1, 0, 1)
        out[2 * i] = c1
        out[2 * i + 1] = c2
        s1 = s0
        s0 = u_int
    return out


# Precompute trellis transitions for K=3 (4 states: 0..3 representing (s0, s1))
_NEXT_STATE = [[0, 0] for _ in range(4)]
_OUTPUT_BITS = [[(0, 0), (0, 0)] for _ in range(4)]
for st in range(4):
    s0 = (st >> 1) & 1
    s1 = st & 1
    for u in (0, 1):
        c1 = u ^ s0 ^ s1
        c2 = u ^ s1
        nxt = (u << 1) | s0
        _NEXT_STATE[st][u] = nxt
        _OUTPUT_BITS[st][u] = (c1, c2)


def viterbi_decode(rx_bits: np.ndarray) -> np.ndarray:
    """Hard-decision Viterbi decoder for R=1/2, K=3 convolutional code."""
    n_steps = len(rx_bits) // 2
    INF = 10**9
    path_metrics = [0, INF, INF, INF]
    survivors = np.zeros((n_steps, 4), dtype=np.uint8)
    prev_states = np.zeros((n_steps, 4), dtype=np.uint8)

    for t in range(n_steps):
        # Cast to Python int to prevent NumPy uint8 overflow warnings
        r1, r2 = int(rx_bits[2 * t]), int(rx_bits[2 * t + 1])
        new_metrics = [INF] * 4
        for st in range(4):
            pm = path_metrics[st]
            if pm >= INF:
                continue
            for u in (0, 1):
                c1, c2 = _OUTPUT_BITS[st][u]
                dist = int(r1 ^ c1) + int(r2 ^ c2)  # Hamming distance branch metric
                nxt = _NEXT_STATE[st][u]
                if pm + dist < new_metrics[nxt]:
                    new_metrics[nxt] = pm + dist
                    prev_states[t, nxt] = st
                    survivors[t, nxt] = u
        path_metrics = new_metrics

    # Traceback from best final state
    state = int(np.argmin(path_metrics))
    decoded = np.zeros(n_steps, dtype=np.uint8)
    for t in range(n_steps - 1, -1, -1):
        decoded[t] = survivors[t, state]
        state = int(prev_states[t, state])

    # Remove 2 flush bits
    return decoded[:-2]


# ------------------------------------------------------------------
# 3. REED-SOLOMON (Byte-level, configurable ECC bytes)
#    Default: nsym=32 -> corrects up to 16 corrupted bytes per block
# ------------------------------------------------------------------
RS_NSYM = 32
RS_CODEC = RSCodec(RS_NSYM)
RS_BLOCK_DATA_BYTES = 255 - RS_NSYM
RS_RATE = RS_BLOCK_DATA_BYTES / 255.0

def rs_encode(bits: np.ndarray) -> tuple[np.ndarray, int]:
    """Pack bits into bytes, encode in RS chunks, return coded bits & original byte length."""
    orig_bytes = np.packbits(bits).tobytes()
    encoded_chunks = []
    for i in range(0, len(orig_bytes), RS_BLOCK_DATA_BYTES):
        chunk = orig_bytes[i : i + RS_BLOCK_DATA_BYTES]
        encoded_chunks.append(bytes(RS_CODEC.encode(chunk)))
    full_bytes = b"".join(encoded_chunks)
    return np.unpackbits(np.frombuffer(full_bytes, dtype=np.uint8)), len(orig_bytes)

def rs_decode(rx_bits: np.ndarray, orig_byte_len: int) -> np.ndarray:
    """Decode RS chunks; on uncorrectable block, fall back to raw data slice."""
    rx_bytes = np.packbits(rx_bits).tobytes()
    decoded_chunks = []
    for i in range(0, len(rx_bytes), 255):
        chunk = rx_bytes[i : i + 255]
        remaining = orig_byte_len - (i // 255) * RS_BLOCK_DATA_BYTES
        expected_len = min(RS_BLOCK_DATA_BYTES, remaining)
        if len(chunk) <= RS_NSYM:
            continue
        try:
            dec = bytes(RS_CODEC.decode(chunk)[0])
        except ReedSolomonError:
            dec = chunk[:expected_len]
        decoded_chunks.append(dec[:expected_len])
    full_bytes = b"".join(decoded_chunks)
    return np.unpackbits(np.frombuffer(full_bytes, dtype=np.uint8))


# ------------------------------------------------------------------
# 4. CHANNELS: AWGN + BURST ERROR INJECTION
# ------------------------------------------------------------------
def awgn_channel(bits: np.ndarray, eb_n0_db: float, code_rate: float = 1.0) -> np.ndarray:
    symbols = 2.0 * bits - 1.0
    eb_n0_lin = 10.0 ** (eb_n0_db / 10.0)
    noise_std = np.sqrt(1.0 / (2.0 * code_rate * eb_n0_lin))
    rx_symbols = symbols + np.random.normal(0.0, noise_std, size=symbols.shape)
    return (rx_symbols >= 0.0).astype(np.uint8)


def burst_error_channel(bits: np.ndarray, burst_len: int = 32, n_bursts: int = 1) -> np.ndarray:
    """Flip consecutive bits to simulate fading or physical scratches."""
    out = bits.copy()
    max_start = len(out) - burst_len
    if max_start <= 0:
        return out
    for _ in range(n_bursts):
        start = np.random.randint(0, max_start)
        out[start : start + burst_len] ^= 1
    return out


# ------------------------------------------------------------------
# 5. RUN AWGN SWEEP & GENERATE WATERFALL PLOT
# ------------------------------------------------------------------
def run_awgn_comparison(n_bits: int = 40_000):
    np.random.seed(42)
    n_bits = (n_bits // 8) * 8
    tx_bits = np.random.randint(0, 2, size=n_bits, dtype=np.uint8)

    hamming_tx = hamming_encode(tx_bits)
    conv_tx = conv_encode(tx_bits)
    rs_tx, rs_orig_len = rs_encode(tx_bits)

    snrs = np.arange(0, 11, 1)
    ber_theory, ber_unc, ber_ham, ber_conv, ber_rs = [], [], [], [], []

    print("=" * 68)
    print(f"{'SNR':>5} | {'Theory':>9} | {'Uncoded':>9} | {'Hamming':>9} | {'Conv':>9} | {'RS(32)':>9}")
    print("-" * 68)

    for snr in snrs:
        bt = 0.5 * erfc(np.sqrt(10.0 ** (snr / 10.0)))
        bu = float(np.mean(tx_bits != awgn_channel(tx_bits, snr, 1.0)))
        bh = float(np.mean(tx_bits != hamming_decode(awgn_channel(hamming_tx, snr, 4.0 / 7.0))[:n_bits]))
        bc = float(np.mean(tx_bits != viterbi_decode(awgn_channel(conv_tx, snr, 0.5))))
        br = float(np.mean(tx_bits != rs_decode(awgn_channel(rs_tx, snr, RS_RATE), rs_orig_len)[:n_bits]))

        ber_theory.append(bt)
        ber_unc.append(bu)
        ber_ham.append(bh)
        ber_conv.append(bc)
        ber_rs.append(br)

        print(f"{snr:3d}dB | {bt:9.6f} | {bu:9.6f} | {bh:9.6f} | {bc:9.6f} | {br:9.6f}")

    print("=" * 68)

    # Plot dark-mode waterfall curve
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.semilogy(snrs, ber_theory, "--", color="#94a3b8", label="Theoretical BPSK (Uncoded)")
    ax.semilogy(snrs, np.maximum(ber_unc, 1e-6), "o-", color="#ef4444", label="Simulated Uncoded")
    ax.semilogy(snrs, np.maximum(ber_ham, 1e-6), "s-", color="#f59e0b", label="Hamming (7,4)")
    ax.semilogy(snrs, np.maximum(ber_conv, 1e-6), "^-", color="#10b981", label="Convolutional (R=1/2, Viterbi)")
    ax.semilogy(snrs, np.maximum(ber_rs, 1e-6), "d-", color="#38bdf8", label=f"Reed-Solomon (nsym={RS_NSYM})")

    ax.set_title("BER vs. Eb/N0 Performance Comparison (AWGN Channel)", fontsize=13, pad=12)
    ax.set_xlabel("Eb/N0 (dB)", fontsize=11)
    ax.set_ylabel("Bit Error Rate (BER, log scale)", fontsize=11)
    ax.set_ylim(1e-5, 0.25)
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    ax.legend(framealpha=0.2)
    plt.tight_layout()
    plt.savefig("ber_curve.png", dpi=150)
    print("\nSaved waterfall plot -> ber_curve.png")


# ------------------------------------------------------------------
# 6. BURST ERROR DEMO
# ------------------------------------------------------------------
def run_burst_demo(burst_len: int = 40):
    np.random.seed(123)
    msg = "Information Theory & Coding: Reed-Solomon crushes burst errors!"
    tx_bits = np.unpackbits(np.frombuffer(msg.encode("utf-8"), dtype=np.uint8))

    rx_unc = burst_error_channel(tx_bits, burst_len=burst_len)
    dec_ham = hamming_decode(burst_error_channel(hamming_encode(tx_bits), burst_len=burst_len))[: len(tx_bits)]
    dec_conv = viterbi_decode(burst_error_channel(conv_encode(tx_bits), burst_len=burst_len))
    rs_tx, orig_len = rs_encode(tx_bits)
    dec_rs = rs_decode(burst_error_channel(rs_tx, burst_len=burst_len), orig_len)[: len(tx_bits)]

    def to_str(b):
        return np.packbits(b).tobytes().decode("utf-8", errors="replace")

    print(f"\n--- Burst Error Demo (1 burst of {burst_len} consecutive flipped bits) ---")
    print(f"Original     : {msg}")
    print(f"Uncoded      : {to_str(rx_unc)}  (errors: {np.sum(tx_bits != rx_unc)})")
    print(f"Hamming(7,4) : {to_str(dec_ham)}  (errors: {np.sum(tx_bits != dec_ham)})")
    print(f"Convolutional: {to_str(dec_conv)}  (errors: {np.sum(tx_bits != dec_conv)})")
    print(f"Reed-Solomon : {to_str(dec_rs)}  (errors: {np.sum(tx_bits != dec_rs)})")


if __name__ == "__main__":
    run_awgn_comparison()
    run_burst_demo()
    