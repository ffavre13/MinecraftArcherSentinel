import cv2
import torch
from mcbot import MinecraftClient
from scripts.arrow import calculate_angle
from scripts.constantes import (
    ENTITIES_RADIUS,
    GRID_SIZE_PX,
    HEIGHT,
    WIDTH,
)
from scripts.points_2d_to_3d import transform_2d_to_3d
from scripts.utils import CNN


def main():
    with MinecraftClient() as mc:
        _ = mc.wait_for_world()
        mc.config(width=WIDTH, height=HEIGHT)
        model = CNN()
        model.load_state_dict(
            torch.load("models/target_detector.pt", weights_only=True)
        )
        model.eval()
        current_target = None
        current_shooting_pos = None
        state = "detection"
        while True:
            match state:
                case "detection":
                    image, _ = mc.step(ticks=20, use=True, frame=True)
                    input_tensor = torch.FloatTensor(image)
                    input_tensor = input_tensor.unsqueeze(0)

                    with torch.no_grad():
                        output = model(input_tensor)
                        output[:, :, :, 0] = torch.sigmoid(output[:, :, :, 0])
                        output = output[0].numpy()

                    possible_targets = []
                    for y in range(len(output)):
                        for x in range(len(output[0])):
                            output[y, x, 0] = round(output[y, x, 0], 3)
                            if output[y, x, 0] > 0.98:
                                possible_targets.append([y, x, output[y, x, :]])

                    if len(possible_targets) == 0:
                        mc.step(10, yaw=15, use=True)
                    else:
                        # Sort by detection probability
                        possible_targets = sorted(
                            possible_targets, key=lambda x: x[2][0], reverse=True
                        )

                        # Sort by distance
                        best_score = possible_targets[0][2][0]
                        best_targets = []

                        for target in possible_targets:
                            if target[2][0] == best_score:
                                best_targets.append(target)

                        best_targets = sorted(best_targets, key=lambda x: x[2][5])

                        # Select the best target
                        current_x = best_targets[0][1]
                        current_y = best_targets[0][0]
                        current_target = best_targets[0][2]

                        current_target_posx = (
                            current_target[1] + current_x
                        ) * GRID_SIZE_PX
                        current_target_posy = (
                            current_target[2] + current_y
                        ) * GRID_SIZE_PX
                        current_distance = current_target[5]

                        annoted_image = cv2.circle(
                            image.copy(),
                            [int(current_target_posx), int(current_target_posy)],
                            3,
                            (255, 0, 0),
                            -1,
                        )
                        cv2.imwrite("frames/tests/target_annoted.png", cv2.cvtColor(annoted_image,cv2.COLOR_BGR2RGB))

                        info = mc.ping()
                        current_shooting_pos = transform_2d_to_3d(
                            [current_target_posx, current_target_posy],
                            current_distance * ENTITIES_RADIUS,
                            info["yaw"],
                            info["pitch"],
                        )
                        state = "shooting"
                case "shooting":
                    info = mc.ping()
                    shooting_yaw, shooting_pitch = calculate_angle(current_shooting_pos)
                    mc.step(
                        ticks=1,
                        yaw=shooting_yaw - info["yaw"],
                        pitch=shooting_pitch - info["pitch"],
                        use=True,
                    )
                    mc.step(ticks=20)
                    mc.turn(15, 10)
                    state = "detection"


if __name__ == "__main__":
    main()
