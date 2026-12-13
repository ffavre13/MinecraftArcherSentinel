import os

import cv2
import numpy as np
from mcbot import MinecraftClient
from PIL import Image
from scripts.constantes import (
    CLASS_ENTITIES,
    DEFAULT_VY,
    END_INDEX,
    ENTITIES_RADIUS,
    FOV,
    GRID_SIZE_PX,
    HEIGHT,
    HIDE_MARGIN,
    IMAGES_PATH,
    MARGIN,
    NUM_LABEL_FEATURE,
    NUM_WAIT_TICKS,
    PLAYER_CAM_HEIGHT,
    SEED,
    START_INDEX,
    WIDTH,
)
from scripts.get_position import get_position
from scripts.utils import get_bounding_box, rotation_x, rotation_y


class hitbox:
    """
    Hitbox class for data acquisition. Projects the 3D points onto a 2D plane to get the data for train the CNN
    """

    def __init__(
        self, center, width, height, points=None, distance=None, entityClass=None
    ):
        self.screen_points = None
        self.bounding_box = None  # bx, by, bw, bh
        self.distance = distance
        self.entityClass = entityClass

        # Compute hitboxes 3D points
        if not points:
            points = []

            points.append(center + np.array([width / 2, 0, width / 2]))
            points.append(center + np.array([-width / 2, 0, width / 2]))
            points.append(center + np.array([-width / 2, 0, -width / 2]))
            points.append(center + np.array([width / 2, 0, -width / 2]))

            points.append(center + np.array([width / 2, height, width / 2]))
            points.append(center + np.array([-width / 2, height, width / 2]))
            points.append(center + np.array([-width / 2, height, -width / 2]))
            points.append(center + np.array([width / 2, height, -width / 2]))

        self.points = points

    def __call__(self, C, yaw, pitch):
        """
        Project 3D hitboxes points to bounding box 2D
        """
        self.translation(C)
        self.rotation(yaw, pitch)
        self.transform_3D_to_2D()
        self.get_bounding_box()

    def translation(self, C):
        """
        Move the camera to [0,0,0] and also translate the points
        """
        self.points = [point - C for point in self.points]

    def rotation(self, yaw, pitch):
        """
        Rotate points to set yaw and pitch to 0 and 0
        """
        yaw = np.deg2rad(yaw)
        pitch = np.deg2rad(-pitch)

        Ry = rotation_y(yaw)
        Rx = rotation_x(pitch)

        self.points = [np.linalg.matmul(Ry, point) for point in self.points]
        self.points = [np.linalg.matmul(Rx, point) for point in self.points]

    def transform_3D_to_2D(self):
        """
        Transform 3d hitbox points to 2D points
        """

        screen_distance = HEIGHT / (2 * np.tan(np.deg2rad(FOV) / 2))
        self.screen_points = [
            np.array(
                [
                    int(WIDTH / 2 - point[0] * screen_distance / point[2]),
                    int(HEIGHT / 2 - point[1] * screen_distance / point[2]),
                ]
            )
            for point in self.points
        ]
        self.screen_points = [
            np.array([max(0, min(points[0], WIDTH)), max(0, min(points[1], HEIGHT))])
            for points in self.screen_points
        ]

    def get_bounding_box(self):
        """
        Compute the bounding box
        """
        x_min = max(0, min([point[0] for point in self.screen_points]))
        x_max = min(WIDTH - 1, max([point[0] for point in self.screen_points]))
        y_min = max(0, min([point[1] for point in self.screen_points]))
        y_max = min(HEIGHT - 1, max([point[1] for point in self.screen_points]))

        bx = int(x_min + (x_max - x_min) / 2)
        by = int(y_min + (y_max - y_min) / 2)
        bw = int(x_max - x_min)
        bh = int(y_max - y_min)

        self.bounding_box = np.array([bx, by, bw, bh])


def display_hitbox_points(image, hitboxes, path):
    """
    Display the 8 corners of the hitbox in 2D and save the picture
    """
    os.makedirs(path, exist_ok=True)

    hitboxes_image = image.copy()
    for hb in hitboxes:
        for point in hb.screen_points:
            if hitboxes_image is not None:
                hitboxes_image = cv2.circle(
                    hitboxes_image, point, radius=0, color=(255, 0, 0), thickness=-1
                )

    if hitboxes_image is not None:
        Image.fromarray(hitboxes_image).save(path + "hitboxes.png")


def display_bounding_box(image, hitboxes, path):
    """
    Display the bounding box and save the picture
    """
    os.makedirs(path, exist_ok=True)

    bounding_box_image = image.copy()
    for hb in hitboxes:
        bx, by, bw, bh = hb.bounding_box
        bounding_box_image = cv2.rectangle(
            bounding_box_image,
            (bx - bw // 2, by - bh // 2),
            (bx + bw // 2, by + bh // 2),
            (255, 0, 0),
            1,
        )

    if bounding_box_image is not None:
        Image.fromarray(bounding_box_image).save(path + "bounding_box.png")


def save_data(hitboxes, num_entities, path):
    """
    Save data
    """
    os.makedirs(path, exist_ok=True)

    data = {
        "hitboxes_points": [hb.screen_points for hb in hitboxes],
        "bounding_boxes": [hb.bounding_box for hb in hitboxes],
        "num_entities_detected": num_entities,
    }

    np.savez(path + "data.npz", data)


def save_label(hitboxes, path):
    """
    Save the label for train the CNN
    """
    os.makedirs(path, exist_ok=True)

    # Copy the hitboxes
    available_hitboxes = [hb for hb in hitboxes]

    if len(available_hitboxes) == 0:
        return

    grids = []

    for y in range(0, HEIGHT, GRID_SIZE_PX):
        tmp_grid_line = []
        for x in range(0, WIDTH, GRID_SIZE_PX):
            possible_candidates = []

            # Get all the hitboxes that the center is in this cell of the grid
            for hb in available_hitboxes:
                if (
                    hb.bounding_box[0] >= x
                    and hb.bounding_box[0] < x + GRID_SIZE_PX
                    and hb.bounding_box[1] >= y
                    and hb.bounding_box[1] < y + GRID_SIZE_PX
                ):
                    possible_candidates.append(hb)

            if possible_candidates:
                possible_candidates = sorted(
                    possible_candidates, key=lambda hb: hb.distance
                )

                # If they are two or more center in the same cell, take the closest one
                current_hitbox = possible_candidates[0]
                available_hitboxes.remove(current_hitbox)

                # Create the label [probability, x, y, w, h, dist, class_prob]
                label = np.array(
                    [
                        1,
                        (current_hitbox.bounding_box[0] - x) / GRID_SIZE_PX,
                        (current_hitbox.bounding_box[1] - y) / GRID_SIZE_PX,
                        current_hitbox.bounding_box[2] / WIDTH,
                        current_hitbox.bounding_box[3] / HEIGHT,
                        current_hitbox.distance / ENTITIES_RADIUS,
                    ]
                )
                for i in range(len(CLASS_ENTITIES)):
                    label = np.append(
                        label,
                        1 if current_hitbox.entityClass == CLASS_ENTITIES[i] else 0,
                    )
            else:
                # No target in this grid cell
                label = np.array([])
                for i in range(NUM_LABEL_FEATURE + len(CLASS_ENTITIES)):
                    label = np.append(label, 0)

            tmp_grid_line.append(label)

        grids.append(tmp_grid_line)

    np.save(path + "label.npy", grids)


def main():
    with MinecraftClient() as mc:
        info = mc.wait_for_world()
        mc.config(width=WIDTH, height=HEIGHT, hide_gui=True)
        np.random.seed(SEED)
        for i in range(START_INDEX, END_INDEX):
            print("[LOG] - The player get a random position")

            # Get a random position
            get_position(mc)

            print("[WAITING] - player should not move")

            # Capture only if the player is not moving
            _, info = mc.step(10)
            vx, vy, vz = info["motion"]
            while vx != 0 or (vy != 0 and vy != DEFAULT_VY) or vz != 0:
                _, info = mc.step(NUM_WAIT_TICKS)
                vx, vy, vz = info["motion"]

            print("[CAPTURE] - image and entities")

            # Get a new image
            image, info = mc.step(
                ticks=1,
                entities={
                    "types": CLASS_ENTITIES,
                    "visibility": True,
                    "radius": ENTITIES_RADIUS,
                },
                frame=True,
            )

            num_entities_detected = np.sum(
                [
                    1
                    for e in info["entities"]
                    if e.in_view and e.line_of_sight and not e.invisible
                ]
            )
            print("[LOG] - Number of detected entities:", num_entities_detected)

            # Save the image 
            if image is not None:
                path = IMAGES_PATH + f"{i}/"
                os.makedirs(path, exist_ok=True)
                Image.fromarray(image).save(path + "before.png")

            # Camera position
            C = np.array(info["pos"]) + np.array([0, PLAYER_CAM_HEIGHT, 0])
            yaw = info["yaw"]
            pitch = info["pitch"]
            hitboxes = []

            for e in info["entities"]:
                if e.in_view and e.line_of_sight and not e.invisible:
                    current_hitbox = hitbox(
                        np.array(e.pos), e.size[0], e.size[1], None, e.distance, e.type
                    )
                    current_hitbox(C, yaw, pitch)

                    # Remove to small hitboxes
                    if (
                        current_hitbox.bounding_box[2] > MARGIN
                        and current_hitbox.bounding_box[3] > MARGIN
                    ):
                        hitboxes.append(current_hitbox)

            # Remove entity if it is behind another entity
            new_hitboxes = []
            for h1 in hitboxes:
                is_hide = False
                for h2 in hitboxes:
                    if h1 != h2:
                        bb_h1 = get_bounding_box([0] + list(h1.bounding_box))
                        bb_h2 = get_bounding_box([0] + list(h2.bounding_box))
                        if (
                            bb_h1[0][0] >= bb_h2[0][0] - HIDE_MARGIN
                            and bb_h1[1][0] <= bb_h2[1][0] + HIDE_MARGIN
                            and bb_h1[0][1] >= bb_h2[0][1] - HIDE_MARGIN
                            and bb_h1[1][1] <= bb_h2[1][1] + HIDE_MARGIN
                            and h1.distance > h2.distance
                        ):
                            is_hide = True
                            break

                if not is_hide:
                    new_hitboxes.append(h1)

            hitboxes = new_hitboxes

            # Display hitbox points
            display_hitbox_points(image, hitboxes, IMAGES_PATH + f"{i}/")

            # Display bounding box
            display_bounding_box(image, hitboxes, IMAGES_PATH + f"{i}/")

            # Save data in a npz file
            save_data(hitboxes, num_entities_detected, IMAGES_PATH + f"{i}/")

            # Save label in a npz file
            save_label(hitboxes, IMAGES_PATH + f"{i}/")


if __name__ == "__main__":
    main()
