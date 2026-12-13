# Minecraft Archer Sentinel
## Description
A minecraft archer sentinel bot that shoot automaticaly on zombie or phantom using only the game images.

## Setup
1. Clone this repository
```bash
git clone https://github.com/ffavre13/MinecraftArcherSentinel.git
```
2. Install the McBot mod [view the documentation](./README-MCBOT.md)
3. Move in the python folder and install the dependencies
```bash
cd python
uv sync
```
## Run archer sentinel
To have good performance with the bot, you should be in a plaine biome. The bot works with zombie and phantom. For the phantom, this bot works only in the nights. For both you should be in creative or if you are in survival, you need to have a bow and arrow in your inventory.
```bash
uv run script/main.py
```
## Project structure
```
📁 python
└─ 📁 scripts
   ├─ 📄 arrow.py           # Contain the arrow physique
   ├─ 📄 constantes.py      # Contain all the constantes for the project
   ├─ 📄 evaluate.py        # Script to evaluate the sentinel
   ├─ 📄 get_data.py        # Data acquisition
   ├─ 📄 get_position.py    # Get random position
   ├─ 📄 main.py            # Main program
   ├─ 📄 points_2d_to_3d.py # Transform 2d points to 3d points
   ├─ 📄 target_tracking.py # Track target between frames
   ├─ 📄 train_CNN.py       # Train CNN
   └─ 📄 utils.py           # CNN model and utils fonctions
```
