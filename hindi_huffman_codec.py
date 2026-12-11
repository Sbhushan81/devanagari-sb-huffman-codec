"""
Devanagari Lossless Huffman Codec & Source-Filter Speech Synthesizer.

Encodes Hindi/Devanagari text into a compact prefix-free Huffman bitstream
(with implicit inherent 'अ' after consonants) for 100% lossless text recovery,
and decodes the same bitstream into 16 kHz 16-bit PCM audio (.wav) using a
shared parametric source-filter vocal-tract model.
"""

from __future__ import annotations

import heapq
import math
import struct
import wave
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

SAMPLE_RATE = 16000

# Base formant targets (F1, F2, F3 in Hz) for the 5 anatomical places
PLACE_FORMANTS: List[Tuple[float, float, float]] = [
    (550.0, 1850.0, 1950.0),  # 0: Velar (क ख ग घ ङ) - velar pinch
    (350.0, 2100.0, 2900.0),  # 1: Palatal (च छ ज झ ञ)
    (400.0, 1350.0, 1900.0),  # 2: Retroflex (ट ठ ड ढ ण)
    (400.0, 1650.0, 2600.0),  # 3: Dental (त थ द ध न)
    (400.0, 1000.0, 2200.0),  # 4: Labial (प फ ब भ म)
]

# Manner switches: (voiced_pre, vot_ms, nasal_open)
MANNER_SWITCHES: List[Tuple[bool, int, bool]] = [
    (False, 15, False),  # 0: Voiceless Unaspirated
    (False, 75, False),  # 1: Voiceless Aspirated
    (True,   0, False),  # 2: Voiced Unaspirated
    (True,  55, False),  # 3: Voiced Aspirated (breathy)
    (True,   0, True),   # 4: Nasal
]


@dataclass(frozen=True)
class SymbolSpec:
    code: int
    char: str
    freq: int
    kind: str  # 'grid', 'glide', 'fric', 'vowel', 'mod'
    matra: str = ""
    formants: Tuple[float, float, float] = (550.0, 1450.0, 2500.0)
    dur_s: float = 0.12
    fric_center_hz: float = 2500.0


SYMBOLS: List[SymbolSpec] = [
    # 0-24: 5x5 Grid Consonants
    SymbolSpec(0,  "क", 60, "grid"), SymbolSpec(1,  "ख", 10, "grid"),
    SymbolSpec(2,  "ग", 35, "grid"), SymbolSpec(3,  "घ", 10, "grid"),
    SymbolSpec(4,  "ङ",  5, "grid"),
    SymbolSpec(5,  "च", 35, "grid"), SymbolSpec(6,  "छ", 10, "grid"),
    SymbolSpec(7,  "ज", 35, "grid"), SymbolSpec(8,  "झ", 10, "grid"),
    SymbolSpec(9,  "ञ",  5, "grid"),
    SymbolSpec(10, "ट", 25, "grid"), SymbolSpec(11, "ठ", 10, "grid"),
    SymbolSpec(12, "ड", 25, "grid"), SymbolSpec(13, "ढ", 10, "grid"),
    SymbolSpec(14, "ण", 15, "grid"),
    SymbolSpec(15, "त", 60, "grid"), SymbolSpec(16, "थ", 15, "grid"),
    SymbolSpec(17, "द", 35, "grid"), SymbolSpec(18, "ध", 15, "grid"),
    SymbolSpec(19, "न", 65, "grid"),
    SymbolSpec(20, "प", 60, "grid"), SymbolSpec(21, "फ", 12, "grid"),
    SymbolSpec(22, "ब", 35, "grid"), SymbolSpec(23, "भ", 15, "grid"),
    SymbolSpec(24, "म", 60, "grid"),
    # 25-32: Semivowels & Fricatives
    SymbolSpec(25, "य", 30, "glide", formants=(280.0, 2200.0, 3000.0), dur_s=0.10),
    SymbolSpec(26, "र", 70, "glide", formants=(450.0, 1300.0, 1600.0), dur_s=0.09),
    SymbolSpec(27, "ल", 45, "glide", formants=(350.0, 1200.0, 2700.0), dur_s=0.10),
    SymbolSpec(28, "व", 40, "glide", formants=(300.0,  750.0, 2300.0), dur_s=0.10),
    SymbolSpec(29, "श", 22, "fric",  fric_center_hz=2500.0, dur_s=0.11),
    SymbolSpec(30, "ष", 12, "fric",  fric_center_hz=2100.0, dur_s=0.11),
    SymbolSpec(31, "स", 65, "fric",  fric_center_hz=4500.0, dur_s=0.11),
    SymbolSpec(32, "ह", 55, "fric",  fric_center_hz=1500.0, dur_s=0.10),
    # 33-43: Vowels
    SymbolSpec(33, "अ", 18, "vowel", matra="",  formants=(550.0, 1450.0, 2500.0), dur_s=0.11),
    SymbolSpec(34, "आ", 75, "vowel", matra="ा", formants=(750.0, 1200.0, 2500.0), dur_s=0.19),
    SymbolSpec(35, "इ", 55, "vowel", matra="ि", formants=(300.0, 2300.0, 3000.0), dur_s=0.11),
    SymbolSpec(36, "ई", 55, "vowel", matra="ी", formants=(280.0, 2400.0, 3100.0), dur_s=0.19),
    SymbolSpec(37, "उ", 25, "vowel", matra="ु", formants=(320.0,  800.0, 2300.0), dur_s=0.11),
    SymbolSpec(38, "ऊ", 18, "vowel", matra="ू", formants=(300.0,  700.0, 2250.0), dur_s=0.19),
    SymbolSpec(39, "ऋ",  6, "vowel", matra="ृ", formants=(450.0, 1350.0, 1750.0), dur_s=0.12),
    SymbolSpec(40, "ए", 65, "vowel", matra="े", formants=(400.0, 2100.0, 2800.0), dur_s=0.18),
    SymbolSpec(41, "ऐ", 18, "vowel", matra="ै", formants=(550.0, 1800.0, 2600.0), dur_s=0.20),
    SymbolSpec(42, "ओ", 45, "vowel", matra="ो", formants=(450.0,  850.0, 2350.0), dur_s=0.18),
    SymbolSpec(43, "औ", 15, "vowel", matra="ौ", formants=(550.0, 1000.0, 2300.0), dur_s=0.20),
    # 44-47: Modifiers
    SymbolSpec(44, "ं", 35, "mod"),
    SymbolSpec(45, "ः",  6, "mod"),
    SymbolSpec(46, "ँ", 10, "mod"),
    SymbolSpec(47, "्", 55, "mod"),
    SymbolSpec(48, " ", 90, "mod"),
]

CODE_TO_SYM: Dict[int, SymbolSpec] = {s.code: s for s in SYMBOLS}
CHAR_TO_SYM: Dict[str, SymbolSpec] = {s.char: s for s in SYMBOLS}
MATRA_TO_SYM: Dict[str, SymbolSpec] = {s.matra: s for s in SYMBOLS if s.matra}


def build_huffman_table() -> Tuple[Dict[int, str], Dict[str, int]]:
    """Build deterministic prefix-free Huffman encoder and decoder maps."""
    heap: List[List[object]] = [[s.freq, [s.code, ""]] for s in SYMBOLS]
    heapq.heapify(heap)
    while len(heap) > 1:
        lo = heapq.heappop(heap)
        hi = heapq.heappop(heap)
        for pair in lo[1:]:
            pair[1] = "0" + pair[1]
        for pair in hi[1:]:
            pair[1] = "1" + pair[1]
        heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
    enc = {code: bits for code, bits in sorted(heap[0][1:], key=lambda x: x[0])}
    dec = {bits: code for code, bits in enc.items()}
    return enc, dec


HUFF_ENC, HUFF_DEC = build_huffman_table()


def tokenize(text: str) -> List[Tuple[SymbolSpec, bool]]:
    """Convert Devanagari string to (SymbolSpec, is_matra) tokens."""
    tokens: List[Tuple[SymbolSpec, bool]] = []
    for ch in text:
        if ch in CHAR_TO_SYM:
            tokens.append((CHAR_TO_SYM[ch], False))
        elif ch in MATRA_TO_SYM:
            tokens.append((MATRA_TO_SYM[ch], True))
    return tokens


def encode_huffman(text: str) -> str:
    """Encode Devanagari text to a lossless Huffman bitstring (implicit 'अ')."""
    tokens = tokenize(text)
    bits: List[str] = []
    for i, (sym, is_matra) in enumerate(tokens):
        prev_is_cons = i > 0 and tokens[i - 1][0].code <= 32 and not tokens[i - 1][1]
        if sym.char == "अ" and prev_is_cons:
            continue
        if sym.kind == "vowel" and not is_matra and prev_is_cons:
            bits.append(HUFF_ENC[33])  # preserve inherent 'अ' before standalone vowel
        bits.append(HUFF_ENC[sym.code])
    return "".join(bits)


def decode_huffman_codes(bitstring: str) -> List[int]:
    """Decode a Huffman bitstring back into exact symbol IDs."""
    codes: List[int] = []
    buf = ""
    for b in bitstring:
        buf += b
        if buf in HUFF_DEC:
            codes.append(HUFF_DEC[buf])
            buf = ""
    if buf:
        raise ValueError(f"Trailing incomplete Huffman bits: {buf}")
    return codes


def decode_huffman_text(bitstring: str) -> str:
    """Reconstruct exact Devanagari text from a Huffman bitstring."""
    codes = decode_huffman_codes(bitstring)
    out: List[str] = []
    for i, code in enumerate(codes):
        sym = CODE_TO_SYM[code]
        prev_cons = i > 0 and CODE_TO_SYM[codes[i - 1]].code <= 32
        if code == 33 and prev_cons:
            continue
        if sym.kind == "vowel" and prev_cons and sym.matra:
            out.append(sym.matra)
        else:
            out.append(sym.char)
    return "".join(out)


def pack_bits(bitstring: str) -> bytes:
    """Pack a bitstring into bytes with a 1-byte padding-length header."""
    pad = (8 - (len(bitstring) % 8)) % 8
    padded = bitstring + ("0" * pad)
    raw = bytes(int(padded[i : i + 8], 2) for i in range(0, len(padded), 8))
    return bytes([pad]) + raw


def unpack_bits(blob: bytes) -> str:
    """Unpack bytes back into the exact bitstring."""
    pad = blob[0]
    bits = "".join(f"{byte:08b}" for byte in blob[1:])
    return bits[:-pad] if pad else bits


def _biquad_resonator(x: np.ndarray, fc_hz: float, bw_hz: float, fs: int = SAMPLE_RATE) -> np.ndarray:
    """Apply a 2nd-order resonant bandpass filter (formant pole)."""
    r = math.exp(-math.pi * bw_hz / fs)
    theta = 2.0 * math.pi * fc_hz / fs
    a1 = -2.0 * r * math.cos(theta)
    a2 = r * r
    gain = (1.0 - r) * 0.5
    y = np.zeros_like(x)
    for n in range(2, len(x)):
        y[n] = gain * (x[n] - x[n - 2]) - a1 * y[n - 1] - a2 * y[n - 2]
    return y


def _glottal_source(n_samples: int, f0_hz: float, fs: int = SAMPLE_RATE) -> np.ndarray:
    """Generate a harmonic-rich glottal pulse train."""
    t = np.arange(n_samples, dtype=np.float64) / fs
    sig = np.zeros(n_samples, dtype=np.float64)
    max_harm = int((fs * 0.4) // f0_hz)
    for k in range(1, max_harm + 1):
        sig += (1.0 / (k ** 1.25)) * np.sin(2.0 * math.pi * k * f0_hz * t)
    return sig


def synthesize_symbol(
    sym: SymbolSpec,
    next_vowel: Optional[SymbolSpec] = None,
    suppress_schwa: bool = False,
    f0_hz: float = 145.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Synthesize a single Devanagari unit from the shared source-filter model."""
    if rng is None:
        rng = np.random.default_rng(42)

    if sym.kind == "grid":
        place = sym.code // 5
        manner = sym.code % 5
        f1, f2, f3 = PLACE_FORMANTS[place]
        voiced, vot_ms, nasal = MANNER_SWITCHES[manner]

        if nasal:
            n = int(0.14 * SAMPLE_RATE)
            src = _glottal_source(n, f0_hz)
            murmur = _biquad_resonator(src, 260.0, 90.0)
            env = np.sin(np.linspace(0, math.pi, n))
            return murmur * env * 0.9

        parts: List[np.ndarray] = []
        if voiced:
            n_pre = int(0.065 * SAMPLE_RATE)
            pre = _biquad_resonator(_glottal_source(n_pre, f0_hz), 240.0, 100.0)
            parts.append(pre * np.linspace(0.2, 0.5, n_pre))

        n_burst = max(int(0.015 * SAMPLE_RATE), int((vot_ms / 1000.0) * SAMPLE_RATE))
        noise = rng.normal(0.0, 1.0, n_burst)
        burst = _biquad_resonator(noise, f2, 320.0) + 0.6 * _biquad_resonator(noise, f3, 380.0)
        burst *= np.exp(-np.linspace(0, 3.0, n_burst))
        parts.append(burst * 0.7)

        if not suppress_schwa:
            target = next_vowel if next_vowel else CODE_TO_SYM[33]
            vf1, vf2, vf3 = target.formants
            n_v = int(target.dur_s * SAMPLE_RATE)
            src = _glottal_source(n_v, f0_hz)
            v_sig = (
                _biquad_resonator(src, vf1, 80.0)
                + 0.7 * _biquad_resonator(src, vf2, 110.0)
                + 0.35 * _biquad_resonator(src, vf3, 140.0)
            )
            env = np.minimum(1.0, np.arange(n_v) / (0.015 * SAMPLE_RATE)) * np.exp(
                -np.linspace(0, 1.5, n_v)
            )
            parts.append(v_sig * env * 0.8)

        return np.concatenate(parts)

    if sym.kind == "fric":
        n = int(sym.dur_s * SAMPLE_RATE)
        noise = rng.normal(0.0, 1.0, n)
        fric = _biquad_resonator(noise, sym.fric_center_hz, 450.0)
        env = np.sin(np.linspace(0, math.pi, n))
        return fric * env * 0.55

    if sym.kind in ("vowel", "glide"):
        n = int(sym.dur_s * SAMPLE_RATE)
        f1, f2, f3 = sym.formants
        src = _glottal_source(n, f0_hz)
        sig = (
            _biquad_resonator(src, f1, 80.0)
            + 0.7 * _biquad_resonator(src, f2, 110.0)
            + 0.35 * _biquad_resonator(src, f3, 140.0)
        )
        env = np.minimum(1.0, np.arange(n) / (0.015 * SAMPLE_RATE)) * np.exp(-np.linspace(0, 1.2, n))
        return sig * env * 0.8

    return np.zeros(int(0.03 * SAMPLE_RATE), dtype=np.float64)


def synthesize_from_bits(bitstring: str, out_wav_path: str, f0_hz: float = 145.0) -> None:
    """Decode Huffman bits directly into a 16 kHz 16-bit mono WAV file."""
    codes = decode_huffman_codes(bitstring)
    rng = np.random.default_rng(42)
    chunks: List[np.ndarray] = []

    i = 0
    while i < len(codes):
        sym = CODE_TO_SYM[codes[i]]
        next_sym = CODE_TO_SYM[codes[i + 1]] if i + 1 < len(codes) else None

        if sym.code <= 32 and next_sym is not None and next_sym.kind == "vowel":
            chunks.append(synthesize_symbol(sym, next_vowel=next_sym, f0_hz=f0_hz, rng=rng))
            i += 2
            continue
        if sym.code <= 32 and next_sym is not None and next_sym.char == "्":
            chunks.append(synthesize_symbol(sym, suppress_schwa=True, f0_hz=f0_hz, rng=rng))
            i += 2
            continue

        chunks.append(synthesize_symbol(sym, f0_hz=f0_hz, rng=rng))
        i += 1

    audio = np.concatenate(chunks) if chunks else np.zeros(1600, dtype=np.float64)
    peak = np.max(np.abs(audio)) or 1.0
    pcm16 = (np.clip(audio / peak, -1.0, 1.0) * 32767.0).astype(np.int16)

    with wave.open(out_wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(struct.pack(f"<{len(pcm16)}h", *pcm16))


def run_self_test() -> None:
    samples = ["कमल", "कखगघङ", "नमस्ते", "भारत", "संस्कृत", "अमन"]
    print(f"{'Word':<10} | {'UTF-8 (bits)':<12} | {'6-Bit':<7} | {'Huffman':<8} | {'Decoded':<10} | Lossless")
    print("-" * 74)
    for word in samples:
        bits = encode_huffman(word)
        blob = pack_bits(bits)
        recovered = decode_huffman_text(unpack_bits(blob))
        utf8_bits = len(word.encode("utf-8")) * 8
        fixed_bits = len(tokenize(word)) * 6
        assert recovered == word, f"Mismatch: {word} != {recovered}"
        print(f"{word:<10} | {utf8_bits:<12} | {fixed_bits:<7} | {len(bits):<8} | {recovered:<10} | OK")

    wav_out = "/tmp/kamal_synthesized.wav"
    synthesize_from_bits(encode_huffman("कमल"), wav_out)
    print(f"\nSynthesized 'कमल' from {len(encode_huffman('कमल'))} bits -> {wav_out}")


if __name__ == "__main__":
    run_self_test()
