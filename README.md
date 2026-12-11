# Devanagari Anatomical & Huffman Codec

A lossless, ultra-low-bitrate **49-symbol Devanagari text codec** paired with a **~1 KB parametric source–filter speech synthesizer** (`16 kHz` 16-bit PCM `.wav`).

Instead of treating Devanagari characters as arbitrary 24-bit UTF-8 codepoints, this project exploits the **5×5 biomechanical consonant matrix** (*sparśa varga*), **implicit inherent vowel (`अ`)**, and **prefix-free Huffman coding** to compress Hindi/Sanskrit text to **~4.98 bits/token** while synthesizing speech directly from the same bitstream.

## Key Features

- **100% Lossless Text Recovery:** Prefix-free 49-symbol Huffman coding (`0–48`) with explicit `अ` boundary handling for post-consonant standalone vowels.
- **4.40× Smaller than UTF-8:** Compresses the 679-token *Vande Mataram* lyrics from **1,867 bytes** (UTF-8) down to **424 bytes** (`vande_mataram.huff`), outperforming `zlib` (500 B), `lzma` (548 B), and 7-bit Indic offsets (595 B).
- **Direct Bitstream-to-Speech Synthesis:** Decodes the compressed bitstream straight into a 3-formant biquad resonator cascade (`y(t) = h(t) ∗ x(t)`) with laryngeal Voice Onset Time (VOT) and nasal coupling switches.
- **Interactive Browser Studio:** Includes `hindi_codec_studio.html` for live encoding, bit-level inspection, and Web Audio API playback in any browser.

## Repository Structure

```text
devanagari-huffman-codec/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── hindi_huffman_codec.py          # Core 49-symbol Huffman codec & 16 kHz WAV synthesizer
├── hindi_codec_studio.html         # Self-contained interactive Web Audio studio
├── data/
│   └── vande_mataram.huff          # 424-byte lossless encoded Vande Mataram (679 tokens)
└── paper/
    ├── devanagari_huffman_paper.pdf
    └── devanagari_huffman_paper.docx
```

## Quick Start

### 1. Install Dependencies

Only `numpy` is required (uses Python's built-in `heapq`, `wave`, and `struct` modules):

```bash
pip install -r requirements.txt
```

### 2. Run the Self-Test & Synthesizer

```bash
python hindi_huffman_codec.py
```

This runs lossless round-trip verification on `कमल`, `कखगघङ`, `नमस्ते`, `भारत`, `संस्कृत`, and `अमन`, and synthesizes `/tmp/kamal_synthesized.wav`.

### 3. Encode, Decode & Synthesize in Python

```python
from hindi_huffman_codec import (
    encode_huffman,
    decode_huffman_text,
    pack_bits,
    unpack_bits,
    synthesize_from_bits,
)

text = "नमस्ते भारत"
bits = encode_huffman(text)
blob = pack_bits(bits)

# Lossless recovery
recovered = decode_huffman_text(unpack_bits(blob))
assert recovered == text

# Direct bitstream -> 16 kHz WAV
synthesize_from_bits(bits, "namaste.wav", f0_hz=145.0)
```

## Benchmark: *Vande Mataram* (679 Tokens)

| Format / Compressor | Size (Bytes) | Bits / Token | Lossless Text | Audio / Decoder Footprint |
| :--- | :---: | :---: | :---: | :--- |
| **UTF-8** | 1,867 B | 22.00 | Yes | Text only |
| **UTF-16** | 1,358 B | 16.00 | Yes | Text only |
| **7-bit Indic** | 595 B | 7.00 | Yes | Text only |
| **`lzma` (UTF-8)** | 548 B | 6.46 | Yes | ~500 KB decoder |
| **6-bit Fixed** | 510 B | 6.00 | Yes | ~1 KB table |
| **`zlib` lvl 9 (UTF-8)** | 500 B | 5.89 | Yes | ~50 KB decoder |
| **Huffman + Implicit `अ` (Ours)** | **424 B** | **4.98** | **Yes** | **~1 KB parametric synth** |
| **`bz2` lvl 9 (UTF-8)** | 420 B | 4.95 | Yes | ~100 KB+ decoder |

## Scope & Limitations

This codec optimizes for **written phonetic identity** rather than expressive singing or natural prosody. Compared to a 2.37 MB `.ogg` recording of *Vande Mataram*, `vande_mataram.huff` is **~5,861× smaller** because it discards melody, speaker timbre, and expressive timing while preserving 100% of the Devanagari text and intelligible robotic formant synthesis.

## License

MIT License — see [LICENSE](LICENSE) for details.
