import math
import queue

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
    """Camera behind the car with the path drawn on the picture (no blinking).
    C: change view, ESC: quit."""
    WIDTH, HEIGHT, FOV = 960, 540, 90.0
    VIEWS = [((-7.0, 3.2), -15.0), ((-13.0, 7.0), -27.0), ((0.0, 30.0), -90.0)]

    def __init__(self, world, ego):
        import pygame   # only needed for this view
        self.pygame, self.world, self.ego = pygame, world, ego
        pygame.init()
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        pygame.display.set_caption("Model test  |  C: view  ESC: quit")
        self.font = pygame.font.Font(None, 28)
        self.focal = self.WIDTH / (2 * math.tan(math.radians(self.FOV) / 2))
        self.index, self.camera = 0, None
        self._attach()

    def _attach(self):
        bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(self.WIDTH))
        bp.set_attribute("image_size_y", str(self.HEIGHT))
        bp.set_attribute("fov", str(self.FOV))
        (x, z), pitch = self.VIEWS[self.index]
        tf = carla.Transform(carla.Location(x=x, z=z), carla.Rotation(pitch=pitch))
        self.images = queue.Queue()
        self.camera = self.world.spawn_actor(bp, tf, attach_to=self.ego)
        self.camera.listen(self.images.put)

    def _detach(self):
        self.camera.stop()
        self.camera.destroy()

    def _project(self, matrix, p):
        """World point -> pixel, or None if behind the camera."""
        x, y, z, _ = matrix @ np.array([p.x, p.y, p.z + 0.2, 1.0])
        if x < 0.5:
            return None
        return (int(self.WIDTH / 2 + self.focal * y / x),
                int(self.HEIGHT / 2 - self.focal * z / x))

    def render(self, frame, path, lines):
        pg = self.pygame
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                raise KeyboardInterrupt
            if event.type == pg.KEYDOWN and event.key == pg.K_c:
                self._detach()
                self.index = (self.index + 1) % len(self.VIEWS)
                self._attach()
                return   # the new camera sends its first picture on the next tick
        try:   # wait for the picture that belongs to this simulation frame
            image = self.images.get(timeout=2.0)
            while image.frame < frame:
                image = self.images.get(timeout=2.0)
        except queue.Empty:
            return
        pixels = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
            (self.HEIGHT, self.WIDTH, 4))[:, :, 2::-1]   # BGRA -> RGB
        self.screen.blit(pg.surfarray.make_surface(pixels.swapaxes(0, 1)), (0, 0))
        matrix = np.array(image.transform.get_inverse_matrix())
        for a, b in zip(path, path[1:]):
            pa, pb = self._project(matrix, a), self._project(matrix, b)
            if pa and pb:
                pg.draw.line(self.screen, (0, 255, 0), pa, pb, 5)
        for i, text in enumerate(lines):
            self.screen.blit(self.font.render(text, True, (255, 255, 0), (0, 0, 0)),
                             (10, 10 + 26 * i))
        pg.display.flip()

    def close(self):
        self._detach()
        self.pygame.quit()
