"""Settings for the Parakeet transcription step."""

SAMPLE_RATE = 16000
DEFAULT_WINDOW_SEC = 45.0
DEFAULT_OVERLAP_SEC = 5.0
# until a GPU is measured; 5min OOM'd an 8GB card
CUDA_WINDOW_SEC = 120.0
CUDA_OVERLAP_SEC = 2.0
CUDA_WINDOW_FLOOR_SEC = 45.0
CUDA_WINDOW_CAP_SEC = 600.0
SEGMENT_MAX_WORDS = 32
SEGMENT_MAX_SEC = 15.0
SEGMENT_PAUSE_SEC = 0.6
WORD_BOUNDARY = "\u2581"
MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2"
)
MODEL_FILES = (
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
)
SKIP_TOKENS = {
    "<blk>",
    "<blank>",
    "<eps>",
    "<sos>",
    "<eos>",
    "<sos/eos>",
    "<unk>",
}
ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "st.", "prof.", "sr.", "jr."}


def window_settings(provider: str) -> tuple[float, float]:
    """Audio window and overlap for a CPU or CUDA run."""
    if provider == "cuda":
        return CUDA_WINDOW_SEC, CUDA_OVERLAP_SEC
    return DEFAULT_WINDOW_SEC, DEFAULT_OVERLAP_SEC
