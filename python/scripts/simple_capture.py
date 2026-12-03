from mcbot import MinecraftClient
from PIL import Image
from scripts.constantes import HEIGHT, WIDTH

if __name__ == "__main__":
    with MinecraftClient() as mc:
        info = mc.wait_for_world()
        mc.config(width=WIDTH, height=HEIGHT, hide_gui=True)
        mc.step(ticks=20)
        for i in range(60):
            image, _ = mc.step(1, frame=True)
            Image.fromarray(image).save(f"frames/tests/tracking/{i}.png")