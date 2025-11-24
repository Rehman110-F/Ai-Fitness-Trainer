import torch
from torch.utils.data import DataLoader
from dataset_creation.trainingwork.models.lstmModel import RegressionLSTM    # updated single-head model
from dataset_creation.trainingwork.utils.dataset import ExerciseDataset
from dataset_creation.trainingwork.utils.train_utils import train_one_epoch, evaluate
from dataset_creation.trainingwork import config
import os

# ---------------------------
# 1️⃣ Load Dataset
# ---------------------------
dataset = ExerciseDataset(config.DATA_DIR, sequence_length=30)
dataloader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)

print(f"Dataset loaded: {len(dataset)} sequences")

# ---------------------------
# 2️⃣ Initialize Model (Regression Only)
# ---------------------------
model = RegressionLSTM(
    input_size=config.INPUT_SIZE,
    hidden_size=config.HIDDEN_SIZE,
    num_layers=config.NUM_LAYERS,
    dropout=config.DROPOUT
).to(config.DEVICE)

# Load previous weights if they exist
model_path = "exercise_lstm_regression.pth"

if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
    print("Loaded previous regression model weights, continuing training.")
else:
    print("No previous model found, starting fresh.")

# ---------------------------
# 3️⃣ Optimizer
# ---------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)

# ---------------------------
# 4️⃣ Training Loop (Regression Only)
# ---------------------------
best_loss = float("inf")  # track lowest validation loss

for epoch in range(config.EPOCHS):
    train_loss = train_one_epoch(model, dataloader, optimizer, config.DEVICE)
    val_loss = evaluate(model, dataloader, config.DEVICE)

    print(f"Epoch {epoch+1}/{config.EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    # Save best model (lowest regression loss)
    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), model_path)
        print(f"Saved new best regression model with Loss: {best_loss:.4f}")

print("Training completed.")
print(f"Best Validation Loss: {best_loss:.4f}")
