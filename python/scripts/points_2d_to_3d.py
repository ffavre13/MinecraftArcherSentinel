import cv2
import numpy as np
from scripts.constantes import FOV, HEIGHT, PLAYER_CAM_HEIGHT, WIDTH
from scripts.utils import rotation_x, rotation_y


def transform_2d_to_3d(point_2d, dist, yaw, pitch, player_pos=None):
    """
    Transform 2d point in the picture to 3d point in the minecraft world
    """
    if player_pos is None:
        player_pos = np.array([0.0, 0.0, 0.0])

    # Get camera position
    player_pos = player_pos + np.array([0, PLAYER_CAM_HEIGHT, 0])

    yaw = np.deg2rad(yaw)
    pitch = np.deg2rad(pitch)
    d = HEIGHT / (2 * np.tan(np.deg2rad(FOV) / 2))

    # Get the x and y on the screen
    y_prime = HEIGHT / 2 - point_2d[1]
    x_prime = WIDTH / 2 - point_2d[0]

    # Get the direction vector from the camera position to the screen x,y position
    direction = np.array([x_prime, y_prime, d])

    # Rotate the direction
    direction = np.matmul(rotation_x(pitch), direction)
    direction = np.matmul(rotation_y(-yaw), direction)

    # Normalize the direction
    direction = direction / np.linalg.norm(direction)

    # Compute the 3d position
    return direction * dist + player_pos


if __name__ == "__main__":
    player_pos = np.array([113, 102 + PLAYER_CAM_HEIGHT, -358.161])
    target_pos = np.array([122, 87, -338])

    target_pos = target_pos - player_pos
    distance = np.linalg.norm(target_pos)
    print(target_pos)

    pitch = 61.8
    yaw = -85.0

    image_x = 231
    image_y = 65

    image = cv2.imread("frames/tests/2d_to_3d.png")
    image = cv2.circle(image, [image_x, image_y], 0, (0, 0, 255), -1)
    cv2.imwrite("frames/tests/2d_to_3d_annoted.png", image)

    print(transform_2d_to_3d(np.array([image_x, image_y]), distance, yaw, pitch))
