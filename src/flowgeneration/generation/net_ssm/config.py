# General parameter
SAVE_PATH = "saved_models/net_ssm_tcp_only_cic"
MODEL_NAME = "4.pth"
VERBOSE = True
USE_END_TOKEN = True

# Tokenizer parameter
PAD_TOKEN = "<|pad|>"
UNK_TOKEN = "<|unk|>"
PKT_TOKEN = "<|pkt|>"
END_TOKEN = "<|end|>"

# Train parameter
BATCH_SIZE_TRAIN = 1
EPOCHS = 30
LR = 5e-4
GRADIENT_CLIP_VALUE = 1.0
MAX_SAMPLE_LENGTH_TRAIN = 50000

# Validation parameter
BATCH_SIZE_VAL = 1
VALIDATE_EVERY = 1
GENERATE_WHILE_TRAINING = False
NUM_SAMPLES_GENERATE = 100
MAX_GENERATE_LENGTH = 50000
LIMIT_VAL_BATCHES = 10000

# Sampling parameter
MAX_LENGTH = 50000
TOP_K = 0
TOP_P = 0.9
MIN_P = 0.0
TEMPERATURE = 1.0
