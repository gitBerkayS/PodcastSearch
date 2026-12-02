# Podcast Search

Downloads podcast episodes, transcribes them on this machine, and searches the text. For someone who already has the audio, or wants to pull it from the built-in RSS feeds, and then look up a phrase.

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
```

The archive unpacks to `models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/`.

NVIDIA GPU runs use a second environment, `.venv-cuda`. The wheel exists for Windows x64 and Linux x64. See `requirements-cuda.txt`.

```powershell
py -3.11 -m venv .venv-cuda
.\.venv-cuda\Scripts\python.exe -m pip install -r requirements-cuda.txt -f https://k2-fsa.github.io/sherpa/onnx/cuda.html
```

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

Search from the test window (CPU env, `.venv`):

```powershell
.\.venv\Scripts\python.exe TEST\search_test_gui.py
```

```bash
.venv/bin/python TEST/search_test_gui.py
```

Or from Python:

```python
from podcastsearch.search.bm25 import build_bm25_index, search_bm25

build_bm25_index()
search_bm25("your query", limit=10)
```

Outputs:

- `data/transcripts/<episode_id>.json`
- `data/chunks/<episode_id>.jsonl`
- `data/bm25/index.json`

Check the model on its bundled clip, `models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/test_wavs/en.wav`:

```powershell
python -c "import json, pathlib; p=pathlib.Path('data/smoke_meta.json'); p.parent.mkdir(parents=True, exist_ok=True); wav=pathlib.Path('models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/test_wavs/en.wav').resolve(); p.write_text(json.dumps([{'episode_id':'parakeet_en_clip','podcast_folder':'samples','audio_file':wav.as_posix()}]), encoding='utf-8')"
python transcribe_episodes.py --meta data/smoke_meta.json --episode-id parakeet_en_clip
python chunk_transcripts.py --episode-id parakeet_en_clip
```

Expect the text `Ask not what your country can do for you, ask what you can do for your country.` Segment `start_sec` is `0.0` and `end_sec` is about `3.8`. The chunk file contains `parakeet_en_clip:0001` with that text and start time.

## Semantic and hybrid search

Semantic search ranks passages by meaning with the embedding model `Qwen/Qwen3-Embedding-0.6B`. Hybrid search combines the BM25 and semantic rankings with reciprocal rank fusion. Both search the same passages as BM25.

The install steps above already add the packages it needs. `requirements.txt` runs the embedding model on the CPU, or on the GPU on Apple Silicon. `requirements-cuda.txt` adds the CUDA 12.6 build of PyTorch, so it runs on an NVIDIA GPU in `.venv-cuda`.

Build the BM25 index and the embeddings after chunking. The model downloads to `.cache/hf/` on the first run.

```powershell
python search_podcasts.py --build
```

Search with all three methods side by side:

```powershell
python search_podcasts.py "animals that fight like boxers"
python search_podcasts.py --method hybrid -k 10 "chip export rules"
python search_podcasts.py
```

Without a query it reads one query per line. Rebuild after new chunks are added.

Or from Python:

```python
from podcastsearch.search.semantic import build_semantic_index, search_semantic
from podcastsearch.search.hybrid import search_hybrid

build_semantic_index()
search_semantic("your query", limit=10)
search_hybrid("your query", limit=10)
```

Outputs:

- `data/semantic/Qwen_Qwen3-Embedding-0.6B.json`
- `data/semantic/Qwen_Qwen3-Embedding-0.6B.npy`

## Evaluation

`evaluate_search.py` compares BM25, semantic and hybrid search on labeled queries. It reports P@5, P@10, R@10, F1@10 and MAP with binary relevance, and nDCG@10 with graded relevance.

1. Write the queries in `eval/queries.json`: `[{"id": "q01", "query": "...", "relevant": {}}]`.
2. Collect the top results of every method for labeling. This writes `eval/pool.md`.

   ```powershell
   python evaluate_search.py pool
   ```

3. Fill `relevant` with `{"<chunk_id>": grade}`. Grade 2 answers the query, grade 1 is partly relevant. Passages left out count as not relevant.
4. Score the methods. This writes `eval/results.md`.

   ```powershell
   python evaluate_search.py
   ```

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

`count_units()` in `podcastsearch/chunk/passages.py` counts whitespace-separated words. Replace it with an embedding model's tokenizer and set the budget to that model's input limit minus its prefix and special tokens.

A segment longer than the budget with no word timings is printed and left out of the chunk file. Regenerate the transcript, then chunk again.

## License

No license file.
