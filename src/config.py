SEED = 42

FEATURES = [
    "smart_1_raw", "smart_4_raw", "smart_5_raw", "smart_7_raw",
    "smart_9_raw", "smart_12_raw", "smart_187_raw", "smart_188_raw",
    "smart_190_raw", "smart_192_raw", "smart_193_raw", "smart_194_raw",
    "smart_195_raw", "smart_197_raw", "smart_198_raw", "smart_199_raw",
    "smart_240_raw", "smart_241_raw", "smart_242_raw",
]

DUPLICATE_FEATURES = ["smart_195_raw", "smart_190_raw", "smart_198_raw"]
FEATURES = [c for c in FEATURES if c not in DUPLICATE_FEATURES]
