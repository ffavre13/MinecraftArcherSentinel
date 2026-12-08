import numpy as np
from mcbot import MinecraftClient
from scripts.constantes import (
    CLASS_ENTITIES,
    DRAG,
    ENTITIES_RADIUS,
    GRAVITY,
    PITCH_MAX_ITERATION,
    PITCH_MIN_ERROR,
    SPAWN_HEIGHT,
    VELOCITY_NORM,
)
from scripts.utils import rotation_x, rotation_y


# https://en.wikipedia.org/wiki/Geometric_series
def velocity_t(tick, velocity_0):
    return DRAG**tick * velocity_0 - GRAVITY * (1 - DRAG**tick) / (1 - DRAG)


def pos_t(tick, velocity_0):
    return (1 - DRAG**tick) / (1 - DRAG) * velocity_0 - GRAVITY * (
        tick - (1 - DRAG**tick) / (1 - DRAG)
    ) / (1 - DRAG)


def angle_to_velocity(yaw, pitch, norm_velocity_0):
    yaw = np.deg2rad(-yaw)
    pitch = np.deg2rad(pitch)

    velocity = np.array([0, 0, 1])
    velocity = np.matmul(rotation_y(yaw), np.matmul(rotation_x(pitch), velocity))
    velocity = velocity / np.linalg.norm(velocity) * norm_velocity_0
    return velocity


def get_tick(velocity_0, horizontale_dist):
    v0x = velocity_0[0]
    v0y = velocity_0[2]

    return np.log(
        1 - (horizontale_dist * (1 - DRAG)) / np.sqrt(v0x**2 + v0y**2)
    ) / np.log(DRAG)


def find_pitch(target_pos, horizontale_dist, yaw, norm_velocity_0):
    min_pitch = 0
    max_pich = 180
    pitch = min_pitch + (max_pich - min_pitch) / 2 - 90

    velocity_0 = angle_to_velocity(yaw, pitch, norm_velocity_0)
    estimated_tick = get_tick(velocity_0, horizontale_dist)
    estimated_pos = pos_t(estimated_tick, velocity_0)
    error = target_pos[1] - estimated_pos[1]

    max_iteration = PITCH_MAX_ITERATION
    current_iterration = 1

    while np.abs(error) > PITCH_MIN_ERROR and current_iterration < max_iteration:
        if error < 0:
            min_pitch = pitch + 90
        else:
            max_pich = pitch + 90

        pitch = min_pitch + (max_pich - min_pitch) / 2 - 90
        velocity_0 = angle_to_velocity(yaw, pitch, norm_velocity_0)
        estimated_tick = get_tick(velocity_0, horizontale_dist)
        estimated_pos = pos_t(estimated_tick, velocity_0)
        error = target_pos[1] - estimated_pos[1]
        current_iterration += 1

    return pitch


# https://minecraft.wiki/w/Arrow
def calculate_angle(target_pos, player_pos=None):
    if player_pos is None:
        player_pos = np.array([0.0, 0.0, 0.0])

    player_pos = player_pos + np.array([0, SPAWN_HEIGHT, 0])

    target_pos = target_pos - player_pos
    norm_velocity_0 = VELOCITY_NORM
    horizontale_dist = np.linalg.norm(np.array([target_pos[0], 0, target_pos[2]]))

    # Calculate the yaw
    vector_z = np.array([0, 0, 1])
    target_pos_xz = np.array([target_pos[0], 0, target_pos[2]])
    yaw = np.rad2deg(
        np.acos(
            np.dot(vector_z, target_pos_xz)
            / (np.linalg.norm(vector_z) * np.linalg.norm(target_pos_xz))
        )
    )

    if target_pos[0] > 0:
        yaw = -yaw

    pitch = find_pitch(
        target_pos,
        horizontale_dist,
        yaw,
        norm_velocity_0,
    )
    return yaw, pitch


if __name__ == "__main__":
    player_pos = np.array([173, 73, -437])
    target_pos = np.array([154, 73, -437])
    test_pitch = 1.0
    test_yaw = 90.0
    print(calculate_angle(target_pos, player_pos))

    with MinecraftClient() as mc:
        info = mc.wait_for_world()
        for _ in range(10):
            info = mc.ping()
            mc.step(ticks=25, use=True)

            entities = mc.get_entities(
                radius=ENTITIES_RADIUS, types=CLASS_ENTITIES, limit=15
            )
            selected_entity = np.random.choice(entities)

            entity_pos = np.array(selected_entity.pos)
            player_pos = info["pos"]

            target_pos = entity_pos - player_pos

            yaw, pitch = calculate_angle(target_pos)

            mc.step(
                ticks=1, yaw=yaw - info["yaw"], pitch=pitch - info["pitch"], use=True
            )
            mc.step(ticks=20)
