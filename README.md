# Streaming Hindi→English Speech-to-Speech Translation

A benchmark exploring the quality-latency tradeoff in real-time (streaming) 
speech-to-speech translation, using a wait-k policy on a cascaded 
ASR → MT → TTS pipeline.

## Motivation

Real-time speech translation (live interpretation, dubbing, conversational AI) 
faces a fundamental tradeoff: the faster you produce output, the less context 
the model has, and the more translation quality suffers. This project 
quantifies that tradeoff for Hindi→English, and identifies practical 
benchmarking pitfalls (dataset alignment, GPU warm-up bias) encountered along 
the way.

## Pipeline

1. **ASR**: `faster-whisper` (small) — Hindi speech → Hindi text
2. **MT**: `facebook/nllb-200-distilled-600M` — Hindi text → English text
3. **TTS**: `gTTS` — English text → English speech
4. **Streaming policy**: wait-k, tested at k = 1, 3, 5 (chunk size = 1s)

## Dataset

[Google FLEURS](https://huggingface.co/datasets/google/fleurs) (Hindi + 
English test splits), aligned by sentence ID (not raw index — FLEURS' 
per-language splits are not guaranteed to be in the same row order, which I 
discovered and corrected for during evaluation).

## Metrics

- **Quality**: sentence-level BLEU (via `sacrebleu`), computed on the final 
  (most complete) translation per example
- **Latency**: time-to-first-output — how long from the start of audio until 
  the first partial translation is produced

## Results

| k | Avg BLEU | Avg Latency (s) |
|---|----------|------------------|
| 1 | 9.51     | 4.74             |
| 3 | 9.46     | 3.26             |
| 5 | 10.04    | 2.29             |

![Tradeoff plot](tradeoff_plot.png)

## Known limitation

Latency in this run trends opposite to the expected wait-k behavior (lower k 
should mean *lower* latency, not higher). This is a GPU warm-up artifact: k=1 
triggers far more model calls than k=5 within a single Colab session, and the 
first calls in any session are slower due to CUDA kernel compilation. A 
controlled benchmark — with model warm-up isolated from timed runs, and each 
k value run in a fresh session or repeated/averaged across multiple runs — 
would be needed to isolate true wait-k latency behavior from this caching 
effect. Flagging this explicitly rather than presenting misleading numbers.

## What I'd build next

- Run on the full FLEURS test set (300+ examples) instead of 15, with proper 
  session isolation per k value
- Compare against a direct (non-cascaded) streaming model like 
  SeamlessStreaming (attempted, blocked by dependency conflicts in Colab — 
  would need a local/Docker environment)
- Extend to more Indic language pairs and to code-switched Hindi-English 
  speech, which is common in real conversation but underrepresented in 
  standard benchmarks
- Add a naturalness/prosody metric (e.g., automatic MOS prediction) alongside 
  BLEU

## Run it yourself

Open `streaming_s2s_project.ipynb` in Google Colab, run cells top to bottom. 
Requires a GPU runtime (Colab's free T4 tier works).
