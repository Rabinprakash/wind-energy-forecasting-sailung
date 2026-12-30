from pathlib import Path

source = Path("train_lstm.py")
destination = Path("train_gru.py")

if not source.exists():
    raise FileNotFoundError(source)

code = source.read_text()

if code.count("tf.keras.layers.LSTM(") != 2:
    raise ValueError(
        "Expected exactly two LSTM layers"
    )

# Replace architecture and output names
code = code.replace("LSTM", "GRU")
code = code.replace("lstm", "gru")

# Validate Python syntax
compile(code, str(destination), "exec")

destination.write_text(code)

print("=" * 65)
print("GRU TRAINING SCRIPT CREATED")
print("=" * 65)

print("Source:", source)
print("Destination:", destination)

print(
    "GRU layers:",
    code.count("tf.keras.layers.GRU(")
)

print(
    "Remaining LSTM layers:",
    code.count("tf.keras.layers.LSTM(")
)

print("Syntax validation: PASSED")
print("Existing LSTM script preserved")
