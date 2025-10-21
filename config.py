# Model configuration
MODEL_CHECKPOINT = "Qwen/Qwen3-VL-8B-Instruct"

# Vision configuration - balanced for accuracy and speed
MIN_PIXELS = 512 * 28 * 28
MAX_PIXELS = 2048 * 28 * 28

# Device configuration
DEVICE = "mps"  # For macOS (Apple Silicon), use "cuda" for NVIDIA GPU

# Attention implementation
ATTN_IMPLEMENTATION = "sdpa"  # Use "flash_attention_2" for CUDA, "sdpa" for MPS

# Generation configuration
DEFAULT_MAX_NEW_TOKENS = 4096

