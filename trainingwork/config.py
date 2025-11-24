import torch
DATA_DIR = r"C:\Users\Zohaib\Desktop\datafolder\exercisedataset_npy"
BATCH_SIZE = 16
LR = 1e-3
EPOCHS = 50
INPUT_SIZE = 119
HIDDEN_SIZE = 128
NUM_LAYERS = 2
NUM_CLASSES = 5
DROPOUT = 0.3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
