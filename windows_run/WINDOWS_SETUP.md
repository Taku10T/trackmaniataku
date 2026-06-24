# TrackMania Hackathon - Windows VM Setup Guide

To run the `train_evolution.py` script on your Windows Virtual Machine, follow these steps:

### 1. Setup the Windows VM & Copy Project
Ensure this `TrackManiaHackathon` folder is copied or cloned into your Windows VM.

### 2. Install Game & Requirements
1. Install **TrackMania Nations Forever (TMNF)** on the Windows VM.
2. Install **TMInterface 1.4.3**, which is required for the python scripts to interact with the game.
3. Install **Python 3.10+** (make sure to check "Add Python to PATH" during installation).

### 3. Configure the Game Window
The computer vision component of the agent expects a specific window configuration to see the road properly.
1. Launch TMNF through the **TMInterface** launcher.
2. Go to the Game Settings / Advanced Display settings.
3. Set the game to **Windowed mode** with a resolution of exactly `1280x960`.
4. Ensure your Windows taskbar is set to "auto-hide" or does not overlap the game window at all.
5. In the game, set the camera to the normal **behind-car camera**.

### 4. Setup the Python Environment
Open **PowerShell** on your Windows VM, navigate to this `TrackManiaHackathon` folder, and run the following commands to create an isolated environment and install dependencies:

```powershell
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
.\.venv\Scripts\activate

# Install the required dependencies
pip install -r requirements.txt
```

### 5. Verify the Vision Setup (Recommended)
Before training, it's a good idea to check if the agent can actually "see" the game window correctly. While in a map with the car on the track:

```powershell
python scripts/02_check_capture.py --config config/default.yaml
```
A debug window will pop up. Confirm that the road is highlighted and you can see the pseudo-LIDAR rays. Move this debug window so it doesn't cover the main game window!

### 6. Run the Training Script
1. Load your desired map in TMNF and put the car on the starting line.
2. Ensure the TMNF window is fully visible and not obstructed by anything else.
3. Run the training script:
```powershell
python scripts/train_evolution.py --config config/default.yaml
```
4. Press **F8** to hand control over to the agent and start the training.

**Controls during training:**
- **F8**: Pause/Resume the agent.
- **Esc**: Emergency Stop.
- If the agent gets badly stuck, you can manually respawn the car yourself and it will continue.
- When you want to stop, simply press `Ctrl+C` in the PowerShell window; the best weights are automatically saved to `best_trackmania_weights.npy`.
