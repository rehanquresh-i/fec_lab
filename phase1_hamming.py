import numpy as np
from scipy.special import erfc

# ------------------------------------------------------------------
# 1. HAMMING (7,4) MATRICES OVER GF(2)
# ------------------------------------------------------------------
# Generator Matrix G (4x7): [I_4 | P]
# Encodes 4 data bits [d0, d1, d2, d3] -> 7-bit codeword
G = np.array([
    [1, 0, 0, 0,  1, 1, 0],
    [0, 1, 0, 0,  1, 0, 1],
    [0, 0, 1, 0,  0, 1, 1],
    [0, 0, 0, 1,  1, 1, 1],
], dtype=np.uint8)

# Parity-Check Matrix H (3x7): [P^T | I_3]
H = np.array([
    [1, 1, 0, 1,  1, 0, 0],
    [1, 0, 1, 1,  0, 1, 0],
    [0, 1, 1, 1,  0, 0, 1],
], dtype=np.uint8)

# Build syndrome lookup table: 3-bit syndrome tuple -> bit index to flip
SYNDROME_TABLE = {tuple(H[:, i]): i for i in range(7)}


# ------------------------------------------------------------------
# 2. TEXT <-> BITS CONVERSION
# ------------------------------------------------------------------
def text_to_bits(text: str) -> np.ndarray:
    """Convert ASCII/UTF-8 string to a 1D array of 0s and 1s."""
    raw_bytes = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    return np.unpackbits(raw_bytes)


def bits_to_text(bits: np.ndarray) -> str:
    """Convert a 1D array of 0s and 1s back to a string."""
    # Trim to multiple of 8
    n_bytes = len(bits) // 8
    packed = np.packbits(bits[: n_bytes * 8])
    return packed.tobytes().decode("utf-8", errors="replace")


# ------------------------------------------------------------------
# 3. HAMMING (7,4) ENCODER & DECODER
# ------------------------------------------------------------------
def hamming_encode(bits: np.ndarray) -> np.ndarray:
    """Encode a bitstream using Hamming (7,4). Pads with zeros if needed."""
    pad_len = (-len(bits)) % 4
    if pad_len:
        bits = np.concatenate([bits, np.zeros(pad_len, dtype=np.uint8)])
    blocks = bits.reshape(-1, 4)
    encoded = (blocks @ G) % 2
    return encoded.flatten().astype(np.uint8)


def hamming_decode(rx_bits: np.ndarray) -> np.ndarray:
    """Decode Hamming (7,4) codewords using syndrome decoding (fixes 1-bit error/block)."""
    blocks = rx_bits.reshape(-1, 7).copy()
    syndromes = (blocks @ H.T) % 2

    for i, syn in enumerate(syndromes):
        key = tuple(syn)
        if key != (0, 0, 0) and key in SYNDROME_TABLE:
            err_idx = SYNDROME_TABLE[key]
            blocks[i, err_idx] ^= 1  # Flip the corrupted bit

    # First 4 bits of each 7-bit systematic codeword are the data bits
    return blocks[:, :4].flatten()


# ------------------------------------------------------------------
# 4. BPSK MODULATION + AWGN CHANNEL
# ------------------------------------------------------------------
def awgn_channel(bits: np.ndarray, eb_n0_db: float, code_rate: float = 1.0) -> np.ndarray:
    """
    Map bits with BPSK (0 -> -1, 1 -> +1), add AWGN noise, and hard-decide back to bits.
    Accounts for code_rate (R = k/n) so Eb/N0 comparison is fair!
    """
    symbols = 2.0 * bits - 1.0  # BPSK mapping
    eb_n0_lin = 10.0 ** (eb_n0_db / 10.0)
    # Noise variance: sigma^2 = 1 / (2 * R * Eb/N0)
    noise_std = np.sqrt(1.0 / (2.0 * code_rate * eb_n0_lin))
    noise = np.random.normal(0.0, noise_std, size=symbols.shape)
    rx_symbols = symbols + noise
    return (rx_symbols >= 0.0).astype(np.uint8)


# ------------------------------------------------------------------
# 5. PHASE 1 VERIFICATION & DEMO
# ------------------------------------------------------------------
def run_ber_sweep(n_bits: int = 100_000):
    np.random.seed(42)
    tx_bits = np.random.randint(0, 2, size=n_bits, dtype=np.uint8)
    coded_bits = hamming_encode(tx_bits)

    print("=" * 72)
    print(f"{'Eb/N0 (dB)':>10} | {'Theoretical':>12} | {'Uncoded Sim':>12} | {'Hamming(7,4)':>12} | {'Gain':>8}")
    print("-" * 72)

    for snr_db in range(0, 11, 2):
        # Theoretical BPSK BER: 0.5 * erfc(sqrt(Eb/N0))
        eb_n0_lin = 10.0 ** (snr_db / 10.0)
        ber_theory = 0.5 * erfc(np.sqrt(eb_n0_lin))

        # Uncoded (Rate = 1)
        rx_uncoded = awgn_channel(tx_bits, snr_db, code_rate=1.0)
        ber_uncoded = np.mean(tx_bits != rx_uncoded)

        # Hamming (7,4) (Rate = 4/7)
        rx_coded = awgn_channel(coded_bits, snr_db, code_rate=4.0 / 7.0)
        dec_bits = hamming_decode(rx_coded)[:n_bits]
        ber_hamming = np.mean(tx_bits != dec_bits)

        gain = (ber_uncoded / ber_hamming) if ber_hamming > 0 else float("inf")
        print(f"{snr_db:10.1f} | {ber_theory:12.6f} | {ber_uncoded:12.6f} | {ber_hamming:12.6f} | {gain:7.2f}x")

    print("=" * 72)


def run_text_demo(message: str = "Hello, Information Theory!", snr_db: float = 4.0):
    np.random.seed(7)
    tx_bits = text_to_bits(message)
    coded_bits = hamming_encode(tx_bits)

    rx_uncoded = awgn_channel(tx_bits, snr_db, code_rate=1.0)
    rx_coded = awgn_channel(coded_bits, snr_db, code_rate=4.0 / 7.0)
    dec_bits = hamming_decode(rx_coded)[: len(tx_bits)]

    print(f"\n--- Text Transmission Demo @ Eb/N0 = {snr_db} dB ---")
    print(f"Original : {message}")
    print(f"Uncoded  : {bits_to_text(rx_uncoded)}  (bit errors: {np.sum(tx_bits != rx_uncoded)})")
    print(f"Hamming  : {bits_to_text(dec_bits)}  (bit errors: {np.sum(tx_bits != dec_bits)})")


if __name__ == "__main__":
    run_ber_sweep()
    run_text_demo()
    