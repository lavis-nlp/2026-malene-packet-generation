# Train Parameters
EPOCHS = 100
BATCH_SIZE = 64
BATCH_SIZE_GENERATION = 100
LR = 5e-5
VALIDATE_EVERY = 1
NUM_SAMPLES_GENERATE = 1000
GENERATE_IN_TRAINING=True
MODEL_PATH="results/gpt/cic-ids-2017/consecutive-binned/"

# Dataset Parameters
INDEX_FILE = "/data/hiwi/hschw001/data/features_extracted/cic-ids-2017-flows_index/metadata.csv"
CAT_COLS = ["is_client", "flow_label", "tcp_flags", "is_tcp"]
CONT_COLS = ["package_length", "time_diff"]
PRELOAD = True
BIN_CONT_VALUES = True
RANDOM_START_TOKEN = False
# LIMIT_DATA = 250000
LIMIT_DATA = 1000000

# Gpt Parameters
GPT_N_POSITIONS=256
GPT_N_EMBD=32
GPT_N_LAYER=4
GPT_N_HEAD=8

# Sampling Parameters
BEAM_WIDTH = 5
MAX_LEN = 253
TEMPERATURE = 1.0
TOP_K = 0
TOP_P = 0.9
ALPHA = 0.0 # length normalization factor (0 means no normalization, 1 means full normalization, etc.
N_WORKERS=1
N_PROCESSES=1
