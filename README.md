# Minecraft Archer Sentinel
## Description
A Minecraft archer sentinel bot that automaticaly shoots at zombies or phantoms using only the game images.

## Project structure
```
📁 assets
   ├─ 📄 CNN.mmd                       # CNN diagram
   └─ 📄 MinecraftArcherSentinel.pdf   # Slides about the project 
📁 python
├─ 📁 metrics               # Metrics about the bot
├─ 📁 models                # Two cnn model one for zombies and one for phantoms
└─ 📁 scripts
   ├─ 📄 arrow.py           # Arrow physics
   ├─ 📄 constantes.py      # All the constantes of the project
   ├─ 📄 evaluate.py        # Script to evaluate the sentinel
   ├─ 📄 get_data.py        # Data acquisition
   ├─ 📄 get_position.py    # Get a random position
   ├─ 📄 main.py            # Main program
   ├─ 📄 points_2d_to_3d.py # Transform 2d points to 3d points
   ├─ 📄 target_tracking.py # Track target between frames
   ├─ 📄 train_CNN.py       # Train CNN
   └─ 📄 utils.py           # CNN model and utility fonctions
```
## Setup
1. Clone this repository
```bash
git clone https://github.com/ffavre13/MinecraftArcherSentinel.git
```
2. Install the McBot mod (see the [documentation](./README-MCBOT.md))
3. Go to the python folder and install the dependencies
```bash
cd python
uv sync
```
## Run archer sentinel
For the bot to perform well, you should be in a plains biome. The bot works with zombies and phantoms. For the phantoms, this bot works only in the night. In both case, you should be in creative or if you are in survival, you need to have a bow and arrows in your inventory.
```bash
uv run scripts/main.py
```
If you wan't to test we phantoms, replace the zombie value of `CLASS_ENTITIES` with phantom in `python/scripts/constantes.py`: `CLASS_ENTITIES = ["phantom"]`
## Examples
### Archer Sentinel vs a player with a zombie skin

https://github.com/user-attachments/assets/3612d4d5-a31a-491c-a520-3a2a7570b3e8

### Archer Sentinel vs phantom

https://github.com/user-attachments/assets/54e3eab4-f207-43a3-86ad-82dd85cc56c9
