# Podcast Search

Downloads podcast episodes, transcribes them on this machine, and searches the transcripts by keyword (BM25), by meaning (embeddings), or with both rankings merged. For someone who already has the audio, or wants to pull it from the built-in RSS feeds, and then look up a phrase or a description.

Run every command from the project root.

## Prerequisites

- Python 3.11
- FFmpeg on `PATH`
- sherpa-onnx 2.0.3 CPU wheels: Windows x64, macOS Apple Silicon, macOS Intel

The speech model is the INT8 ONNX export of NVIDIA Parakeet TDT 0.6B v3. `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, and `tokens.txt` must come from the same archive.

## Install

### Windows PowerShell

```powershell
winget install --id Gyan.FFmpeg -e
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -L --fail -o models\parakeet-v3-int8.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2
tar.exe -xjf models\parakeet-v3-int8.tar.bz2 -C models
python search_podcasts.py --download-model
```

If `Activate.ps1` is blocked, call `.\.venv\Scripts\python.exe` where the commands below say `python`.

### macOS

```bash
brew install ffmpeg
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p models
curl -L --fail -o models/parakeet-v3-int8.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2
tar -xjf models/parakeet-v3-int8.tar.bz2 -C models
python search_podcasts.py --download-model
```

The speech archive unpacks to `models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/`. The embedding command writes `models/Qwen_Qwen3-Embedding-0.6B/` from Hugging Face commit `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` of `Qwen/Qwen3-Embedding-0.6B`. A later commit on the Hub is not fetched. Copy the `models/` folder to another machine and search does not contact Hugging Face.

NVIDIA GPU runs use a second environment, `.venv-cuda`. The wheel exists for Windows x64 and Linux x64. See `requirements-cuda.txt`.

```powershell
py -3.11 -m venv .venv-cuda
.\.venv-cuda\Scripts\python.exe -m pip install -r requirements-cuda.txt -f https://k2-fsa.github.io/sherpa/onnx/cuda.html
```

`requirements.txt` installs PyTorch for CPU on Windows and for the GPU on Apple Silicon. `requirements-cuda.txt` installs the CUDA 12.6 build so the same embedding weights run on an NVIDIA GPU in `.venv-cuda`. On Windows that CPU wheel is what `.venv` uses; fp16 is only used when CUDA or Apple MPS is available.

## Quickstart

Download the built-in feeds. This writes audio files and `data/episodes_meta.json`.

```powershell
python PodcastDownloader.py
```

Or open the desktop window:

```powershell
python podcast_gui.py
```

Transcribe one episode. `EPISODE_ID` is the `episode_id` field in `data/episodes_meta.json`.

```powershell
python transcribe_episodes.py --episode-id "EPISODE_ID"
```

Transcribe every episode in that file:

```powershell
python transcribe_episodes.py
```

Cut the transcript into passages:

```powershell
python chunk_transcripts.py --episode-id "EPISODE_ID"
```

Search from a test window (CPU env, `.venv`). Each window's Build button writes a current index from `data/chunks`:

```powershell
.\.venv\Scripts\python.exe TEST\bm25_test_gui.py
.\.venv\Scripts\python.exe TEST\embedding_test_gui.py
.\.venv\Scripts\python.exe TEST\hybrid_test_gui.py
```

```bash
.venv/bin/python TEST/bm25_test_gui.py
.venv/bin/python TEST/embedding_test_gui.py
.venv/bin/python TEST/hybrid_test_gui.py
```

The BM25 window builds the keyword index. The embedding window rebuilds that keyword index, then embeds it. The hybrid window rebuilds both and merges the two rankings. Embedding and hybrid load `models/Qwen_Qwen3-Embedding-0.6B/` and do not download it.

Build both indexes from the command line and print BM25, semantic, and hybrid hits.

```powershell
python search_podcasts.py --build
python search_podcasts.py "animals that fight like boxers"
python search_podcasts.py --method hybrid -k 10 "chip export rules"
python search_podcasts.py
```

The last command reads one query per line.

Or from Python:

```python
from podcastsearch.search import (
    build_bm25_index,
    build_semantic_index,
    search_bm25,
    search_hybrid,
    search_semantic,
)

build_bm25_index()
build_semantic_index()
search_bm25("your query", limit=10)
search_semantic("your query", limit=10)
search_hybrid("your query", limit=10)
```

Outputs:

- `data/transcripts/<episode_id>.json`
- `data/chunks/<episode_id>.jsonl`
- `data/bm25/index.json`
- `data/semantic/Qwen_Qwen3-Embedding-0.6B.json`

Check the model on its bundled clip, `models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/test_wavs/en.wav`:

```powershell
python -c "import json, pathlib; p=pathlib.Path('data/smoke_meta.json'); p.parent.mkdir(parents=True, exist_ok=True); wav=pathlib.Path('models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/test_wavs/en.wav').resolve(); p.write_text(json.dumps([{'episode_id':'parakeet_en_clip','podcast_folder':'samples','audio_file':wav.as_posix()}]), encoding='utf-8')"
python transcribe_episodes.py --meta data/smoke_meta.json --episode-id parakeet_en_clip
python chunk_transcripts.py --episode-id parakeet_en_clip
```

Expect the text `Ask not what your country can do for you, ask what you can do for your country.` Segment `start_sec` is `0.0` and `end_sec` is about `3.8`. The chunk file contains `parakeet_en_clip:0001` with that text and start time.

## Configuration

Finished transcripts are skipped. `--regenerate` rewrites them. A failed episode is logged by id and the batch continues. `data/transcripts/<episode_id>.json` is replaced only after that episode succeeds.

`episode_id` joins the audio, the transcript, and the chunks. The downloader builds it from the episode's position in the RSS feed at download time, so a later download of "episode 1" can be a different file. Copy the same download to each machine.

Paths in `audio_file` may be absolute or relative to the project. Metadata from another computer:

```powershell
python transcribe_episodes.py --audio-root "D:\PodcastAudio" --episode-id "EPISODE_ID"
```

```bash
python transcribe_episodes.py --audio-root "/Users/me/PodcastAudio" --episode-id "EPISODE_ID"
```

That opens `<audio-root>/<podcast_folder>/<filename>`.

Audio is decoded to mono 16 kHz. CPU windows are 45 seconds with 5 seconds of overlap. Timestamps are seconds from the start of the episode, and each word keeps its own timing.

Chunk defaults are 120 words and one overlapping segment. Overlap counts toward the 120-word budget. A passage that would only repeat the overlap is skipped. A short final passage is kept. `chunk_id` looks like `EPISODE_ID:0001` and stays the same while the transcript and these settings stay the same. After changing the size, rerun the chunk command. The transcript is left as it is.

```powershell
python chunk_transcripts.py --max-words 120 --overlap-segments 1
```

Passages are counted in whitespace-separated words. The default budget is 120 words. The embedding model tokenizes at search time. The chunk size stays in words so `chunk_id` values stay aligned with `eval/queries.json`.

A segment longer than the budget with no word timings is printed and left out of the chunk file. Regenerate the transcript, then chunk again.

Semantic search embeds those same passages with the local copy of `Qwen/Qwen3-Embedding-0.6B` at commit `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` and ranks them by cosine similarity. Vectors are float16 on CUDA and on Apple MPS, and float32 on CPU. Hybrid search merges the BM25 list and the semantic list with reciprocal rank fusion (`k = 60`, depth 100). Rebuild both indexes after the chunks change. The semantic json names the `.npy` file beside it, so a failed rebuild does not replace a good index. Search reads `models/` and does not contact Hugging Face. Run `python search_podcasts.py --download-model` again to replace the weights with that same commit.

Score the three methods on the labeled queries in `eval/queries.json`. Grade 2 answers the query, grade 1 is partly relevant, and a passage left out counts as not relevant. The labels store `chunk_id`, so they only fit that chunk set. `eval/results.md` is the macOS scorecard for the fp16 transcripts in that collection. The install above transcribes with the INT8 model, which changes the words, so those labels no longer apply. Re-embedding the same chunks on Windows CPU uses float32 and can move the scores. See `eval/README.md`.

```powershell
python evaluate_search.py pool
python evaluate_search.py
```

`pool` writes `eval/pool.md` for labeling. The second command prints P@5, P@10, R@10, F1@10, MAP, and nDCG@10, and writes `eval/results.md`.

## License

No license file.
