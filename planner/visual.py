import math

import carla
import numpy as np


def follow_car(world, ego):
    """Chase camera behind and above the ego car."""
    tf = ego.get_transform()
    yaw = math.radians(tf.rotation.yaw)
    loc = tf.location + carla.Location(x=-10 * math.cos(yaw), y=-10 * math.sin(yaw), z=7)
    world.get_spectator().set_transform(
        carla.Transform(loc, carla.Rotation(pitch=-28, yaw=tf.rotation.yaw)))


def draw_scene(world, ego, graph, candidates, path, grid, life):
    """Green: path. Blue: candidate goals. Red: obstacles."""
    debug, up = world.debug, carla.Location(z=0.4)
    for key in candidates:
        debug.draw_point(graph.nodes[key].transform.location + up, size=0.08,
                         color=carla.Color(0, 0, 255), life_time=life)
    for a, b in zip(path, path[1:]):
        debug.draw_line(a + up, b + up, thickness=0.15,
                        color=carla.Color(0, 255, 0), life_time=life)
    tf = ego.get_transform()
    yaw = math.radians(tf.rotation.yaw)
    for o in grid.obstacles:
        point = carla.Location(
            x=tf.location.x + o.x * math.cos(yaw) - o.y * math.sin(yaw),
            y=tf.location.y + o.x * math.sin(yaw) + o.y * math.cos(yaw),
            z=tf.location.z + 2.0)
        debug.draw_point(point, size=0.15, color=carla.Color(255, 0, 0), life_time=life)
        debug.draw_string(point, o.name, color=carla.Color(255, 0, 0), life_time=life)


class ThirdPersonView:
    """Own window with a camera behind the car. C: change view, ESC: quit."""
    WIDTH, HEIGHT = 960, 540
    VIEWS = [((-7.0, 3.2), -15.0), ((-13.0, 7.0), -27.0), ((0.0, 30.0), -90.0)]

    def __init__(self, world, ego):
        import pygame   # only needed for this view
        self.pygame, self.world, self.ego = pygame, world, ego
        pygame.init()
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        pygame.display.set_caption("Third-person view  |  C: view  ESC: quit")
        self.font = pygame.font.Font(None, 28)
        self.index, self.image, self.camera = 0, None, None
        self._attach()

    def _attach(self):
        bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(self.WIDTH))
        bp.set_attribute("image_size_y", str(self.HEIGHT))
        (x, z), pitch = self.VIEWS[self.index]
        tf = carla.Transform(carla.Location(x=x, z=z), carla.Rotation(pitch=pitch))
        self.camera = self.world.spawn_actor(bp, tf, attach_to=self.ego)
        self.camera.listen(self._store)

    def _store(self, image):
        self.image = bytes(image.raw_data)

    def _detach(self):
        self.camera.stop()
        self.camera.destroy()

    def render(self, ego, title):
        pg = self.pygame
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                raise KeyboardInterrupt
            if event.type == pg.KEYDOWN and event.key == pg.K_c:
                self._detach()
                self.index = (self.index + 1) % len(self.VIEWS)
                self._attach()
        if self.image is not None:
            frame = np.frombuffer(self.image, dtype=np.uint8).reshape(
                (self.HEIGHT, self.WIDTH, 4))[:, :, 2::-1]   # BGRA -> RGB
            self.screen.blit(pg.surfarray.make_surface(frame.swapaxes(0, 1)), (0, 0))
        v = ego.get_velocity()
        text = f"{title}   speed {3.6 * math.hypot(v.x, v.y):.0f} km/h"
        self.screen.blit(self.font.render(text, True, (255, 255, 0), (0, 0, 0)), (10, 10))
        pg.display.flip()

    def close(self):
        self._detach()
        self.pygame.quit()
