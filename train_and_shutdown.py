import os
import subprocess
import sys

if __name__ == "__main__":
    try:
        # Run the training script
        print("Starting training...")
        exit_code = subprocess.run([sys.executable, "src/train_model.py", "--use-gpu"], check=True).returncode

        if exit_code == 0:
            print("Training completed successfully. The system will shut down in 1 minute.")
            # Schedule shutdown in 1 minute
            subprocess.run("shutdown /s /t 60", shell=True)
        else:
            print("Training script exited with errors. System will not shut down.")
    except subprocess.CalledProcessError as e:
        print(f"Training failed with error: {e}")
        print("System will not shut down.")