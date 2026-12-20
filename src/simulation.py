"""Run this file in PyCharm. All dimensions are metres, forces are newtons."""
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pybullet as p

# ================= НАСТРОЙКИ СИМУЛЯЦИИ =================
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / 'data/models_pla50/part_012/model.urdf'  # Путь к детали
JAW_PATH = ROOT / 'data/gripper/jaw_25x20x4'  # Папка геометрии губки

# Время и физика
DT = 1 / 240  # Шаг физики, с
REALTIME_DELAY = DT  # Пауза между шагами на экране, с; 0 — без ограничения
GRAVITY = 9.81  # Ускорение свободного падения, м/с²
SOLVER_ITERATIONS = 150  # Количество итераций решателя контактов
ENABLE_FILE_CACHING = 0  # Кэш файлов Bullet: 0 — выключен
mu_contact = 0.25  # Эффективное трение PLA–PLA; трение поверхности = sqrt(mu_contact)
RESTITUTION = 0.0  # Коэффициент отскока детали и губок
COLLISION_MARGIN = 0.00005  # Отступ геометрии столкновений, м
JAW_DAMPING = 0.05  # Демпфирование приводов губок
JAW_CARRIAGE_MASS = 0.02  # Масса одной губки с кареткой, кг
GRIPPER_BASE_MASS = 0  # Масса основания, кг; 0 — неподвижное
MESH_SCALE = (1, 1, 1)  # Масштаб файлов губок, уже заданных в метрах

# Начальное положение и сцена
INITIAL_PART_Z = 0.0155  # Высота центра детали перед захватом, м
INITIAL_GRIPPER_Z = 0.0155  # Высота центра губок перед захватом, м
INITIAL_ANGLE = 0.0  # Начальный поворот детали вокруг вертикали, градусы
INITIAL_OFFSET_X = 0.0  # Начальное смещение детали по X сцены, м
INITIAL_JAW_CLEARANCE = 0.006  # Добавка к половине ширины детали для разведения губок, м
MIN_JAW_CENTER_DISTANCE = 0.0021  # Минимальное расстояние центра губки от оси захвата, м
JAW_YAW_DEG = 90  # Поворот геометрии губки вокруг вертикали, градусы
TABLE_HALF_EXTENTS = (0.15, 0.12, 0.01)  # Полуразмеры стола X/Y/Z, м
TABLE_POSITION = (0, 0, -0.01)  # Центр стола X/Y/Z, м; верхняя грань на Z = 0
TABLE_MASS = 0  # Масса стола, кг; 0 — неподвижный

# Последовательность захвата
INITIAL_FORCE = 1.0  # Начальное усилие НА ОДНУ губку, Н
APPROACH_SPEED = 0.01  # Скорость сближения до касания обеих губок, м/с
CLAMP_SPEED = 0.020  # Скорость привода после включения усилия, м/с
HOLD_DELAY = 0.6  # Пауза между включением усилия и подъёмом, с
LIFT_HEIGHT = 0.20  # Высота подъёма губок, м
LIFT_SPEED = 0.025  # Скорость подъёма, м/с
RESULT_HOLD_TIME = 2.0  # Выдержка после полного подъёма до результата, с
APPROACH_TIMEOUT_EXTRA = 2.0  # Запас времени поиска контакта сверх пути/скорости, с

# Проверка касания и удержания
TOUCH_DISTANCE = 0.0  # Максимальный зазор первоначального касания, м
DROPPED_CENTER_HEIGHT = 0.05  # Центр детали не выше этого уровня над столом — выпала, м
# X/Y/Z ниже — компоненты вектора относительного поворота в осях сцены.
# Его длина — полный угол поворота; измерение включает подъём и выдержку.

# Управление: шаги, пределы и клавиши
FORCE_STEP = 0.1  # Изменение усилия одним нажатием, Н
MIN_FORCE = 0.0  # Минимальное усилие на губку, Н
MAX_FORCE = 20.0  # Максимальное усилие на губку, Н
ANGLE_STEP_DEG = 5  # Изменение угла одним нажатием, градусы
FULL_TURN_DEG = 360  # Полный оборот для нормализации угла, градусы
OFFSET_STEP = 0.005  # Изменение смещения по X одним нажатием, м
MIN_OFFSET_X = -0.10  # Минимальное смещение по X, м
MAX_OFFSET_X = 0.10  # Максимальное смещение по X, м
FORCE_ROUND_DIGITS = 2  # Знаков после запятой при изменении усилия
OFFSET_ROUND_DIGITS = 3  # Знаков после запятой при изменении смещения
KEY_FORCE_DOWN = ord('q')  # Уменьшить усилие
KEY_FORCE_UP = ord('e')  # Увеличить усилие
KEY_ROTATE_LEFT = ord('a')  # Уменьшить угол
KEY_ROTATE_RIGHT = ord('d')  # Увеличить угол
KEY_OFFSET_UP = ord('w')  # Сдвинуть деталь в +X
KEY_OFFSET_DOWN = ord('s')  # Сдвинуть деталь в −X
KEY_RESTART = ord(' ')  # Повторить опыт: пробел
KEY_EXIT = 27  # Выход: Esc

# Камера и надписи; цвета RGB/RGBA от 0 до 1
SHOW_DEBUG_GUI = 0  # Стандартные панели PyBullet: 0 — скрыть
CAMERA_DISTANCE = 0.55  # Расстояние камеры, м
CAMERA_YAW = 35  # Азимут камеры, градусы
CAMERA_PITCH = -25  # Наклон камеры, градусы
CAMERA_TARGET = (0, 0, 0.12)  # Точка, на которую смотрит камера, м
TABLE_COLOR = (0.55, 0.55, 0.55, 1)  # Цвет стола RGBA
JAW_COLOR = (0.25, 0.45, 0.85, 1)  # Цвет губок RGBA
UI_UPDATE_STEPS = 24  # Обновлять текст каждые N шагов физики
STATUS_POSITION = (-0.12, 0, 0.28)  # Положение строки параметров, м
RESULT_POSITION = (-0.12, 0, 0.31)  # Положение результата и ожидания, м
STATUS_TEXT_SIZE = 1.1  # Размер строки параметров
WAIT_TEXT_SIZE = 1.5  # Размер надписи ожидания
RESULT_TEXT_SIZE = 1.8  # Размер результата
WAIT_COLOR = (0.1, 0.1, 0.1)  # Цвет ожидания RGB
SUCCESS_COLOR = (0, 0.65, 0)  # Цвет успеха RGB
FAILURE_COLOR = (0.9, 0, 0)  # Цвет провала RGB
ROTATION_POSITION = (-0.12, 0, 0.34)  # Положение надписи о провороте, м
ROTATION_TEXT_SIZE = 1.1  # Размер надписи о провороте
SAG_POSITION = (-0.12, 0, 0.37)  # Положение строки просадки центра детали, м
SAG_TEXT_SIZE = 1.1  # Размер строки просадки
# Масса, инерция и цвет детали берутся из MODEL_PATH (URDF).
# Индексы звеньев, компоненты векторов и нулевые состояния ниже — структура модели.
# =========================================================


@dataclass(frozen=True)
class SimulationSettings:
    """Настройки опыта. Расстояния — м, время — с, силы — Н, углы — градусы."""

    time_step: float = DT  # Шаг физики; DIRECT использует тот же шаг, что GUI
    mu_contact: float = mu_contact  # Эффективное трение контакта PLA–PLA
    gravity: float = GRAVITY  # Ускорение свободного падения
    solver_iterations: int = SOLVER_ITERATIONS  # Итерации решателя контактов
    model_path: Path = MODEL_PATH  # URDF детали
    jaw_path: Path = JAW_PATH  # Папка геометрии губок
    restitution: float = RESTITUTION  # Отскок
    collision_margin: float = COLLISION_MARGIN  # Отступ геометрии столкновений
    jaw_damping: float = JAW_DAMPING  # Демпфирование приводов
    jaw_carriage_mass: float = JAW_CARRIAGE_MASS  # Масса губки и каретки
    initial_part_z: float = INITIAL_PART_Z  # Начальная высота центра детали
    initial_gripper_z: float = INITIAL_GRIPPER_Z  # Начальная высота схвата
    initial_jaw_clearance: float = INITIAL_JAW_CLEARANCE  # Запас разведения губок
    min_jaw_center_distance: float = MIN_JAW_CENTER_DISTANCE  # Ограничитель закрытия
    approach_speed: float = APPROACH_SPEED  # Скорость до касания
    clamp_speed: float = CLAMP_SPEED  # Скорость после включения усилия
    hold_delay: float = HOLD_DELAY  # Задержка перед подъёмом
    lift_height: float = LIFT_HEIGHT  # Высота подъёма
    lift_speed: float = LIFT_SPEED  # Скорость подъёма
    result_hold_time: float = RESULT_HOLD_TIME  # Выдержка наверху
    approach_timeout_extra: float = APPROACH_TIMEOUT_EXTRA  # Запас поиска контакта
    touch_distance: float = TOUCH_DISTANCE  # Зазор касания
    dropped_center_height: float = DROPPED_CENTER_HEIGHT  # Порог падения над столом
    placement_mode: str = 'world_x'  # world_x: старое смещение сцены; part_point: точка X детали

    def __post_init__(self):
        if self.placement_mode not in ('world_x', 'part_point'):
            raise ValueError('placement_mode must be world_x or part_point')
        positive = ('time_step', 'gravity', 'jaw_carriage_mass', 'approach_speed',
                    'clamp_speed', 'lift_height', 'lift_speed', 'min_jaw_center_distance')
        nonnegative = ('mu_contact', 'restitution', 'collision_margin', 'jaw_damping',
                       'initial_jaw_clearance', 'hold_delay', 'result_hold_time',
                       'approach_timeout_extra', 'dropped_center_height')
        for name in positive + nonnegative + ('initial_part_z', 'initial_gripper_z', 'touch_distance'):
            value = getattr(self, name)
            if not math.isfinite(value) or (name in positive and value <= 0) or (name in nonnegative and value < 0):
                raise ValueError(f'Invalid setting {name}: {value}')
        if not isinstance(self.solver_iterations, int) or self.solver_iterations < 1:
            raise ValueError('solver_iterations must be a positive integer')
        for name in ('model_path', 'jaw_path'):
            object.__setattr__(self, name, Path(getattr(self, name)).resolve())
        if not self.model_path.is_file():
            raise FileNotFoundError(f'Model URDF is missing: {self.model_path}')
        if not (self.jaw_path / 'visual.obj').is_file():
            raise FileNotFoundError(f'Jaw visual mesh is missing: {self.jaw_path / "visual.obj"}')
        if not list(self.jaw_path.glob('prism_*.obj')):
            raise FileNotFoundError('Jaw collision prism_*.obj files are missing')


def rotation_delta_deg(reference, current):
    """Вектор кратчайшего поворота current * inverse(reference) в осях сцены."""
    ax, ay, az, aw = current
    bx, by, bz, bw = (-reference[0], -reference[1], -reference[2], reference[3])
    q = [aw*bx + ax*bw + ay*bz - az*by,
         aw*by - ax*bz + ay*bw + az*bx,
         aw*bz + ax*by - ay*bx + az*bw,
         aw*bw - ax*bx - ay*by - az*bz]
    if q[3] < 0:  # q и -q задают одну ориентацию; выбираем угол <= 180°.
        q = [-v for v in q]
    sine = math.sqrt(sum(v*v for v in q[:3]))
    if sine < 1e-12:
        return [0.0, 0.0, 0.0]
    factor = math.degrees(2 * math.atan2(sine, q[3])) / sine
    return [v * factor for v in q[:3]]


def initial_scene_pose(angle, offset_x, settings):
    """Начальная поза ДО контакта, в системе URDF/сетки (центр масс = начало).

    world_x: offset_x — перенос детали по X сцены, поворот вокруг её начала.
    part_point: offset_x — X фиксированной точки детали; вращение вокруг этой
    точки сохраняет её под серединой неподвижного схвата. Линия смыкания в
    системе детали имеет угол 90° - angle в обоих режимах.
    """
    radians = math.radians(angle)
    position = [offset_x, 0, settings.initial_part_z]
    if settings.placement_mode == 'part_point':
        position = [-offset_x * math.cos(radians), -offset_x * math.sin(radians),
                    settings.initial_part_z]
    return dict(
        frame='urdf_link_com_centered', placement_mode=settings.placement_mode,
        part_position_m=position,
        part_orientation_xyzw=list(p.getQuaternionFromEuler([0, 0, radians])),
        gripper_midpoint_m=[0, 0, settings.initial_gripper_z],
        closing_axis_world=[0, 1, 0],
    )


def load_part(client, angle, offset_x, settings):
    # Relative filenames avoid PyBullet's Windows Unicode path limitation.
    previous = Path.cwd()
    pose = initial_scene_pose(angle, offset_x, settings)
    try:
        os.chdir(ROOT)
        return p.loadURDF(
            Path(os.path.relpath(settings.model_path, ROOT)).as_posix(), basePosition=pose['part_position_m'],
            baseOrientation=pose['part_orientation_xyzw'],
            useFixedBase=False, flags=p.URDF_USE_INERTIA_FROM_FILE,
            physicsClientId=client,
        )
    finally:
        os.chdir(previous)


def create_box(half_extents, position, mass, color, client):
    collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents, physicsClientId=client)
    visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color, physicsClientId=client)
    return p.createMultiBody(mass, collision, visual, position, physicsClientId=client)


def create_gripper(gap, client, settings):
    previous = Path.cwd()
    try:
        os.chdir(ROOT)
        files = sorted(Path(os.path.relpath(path, ROOT)).as_posix() for path in settings.jaw_path.glob('prism_*.obj'))
        collision = p.createCollisionShapeArray(
            shapeTypes=[p.GEOM_MESH] * len(files), fileNames=files,
            meshScales=[MESH_SCALE] * len(files), physicsClientId=client)
        visual = p.createVisualShape(
            p.GEOM_MESH, fileName=Path(os.path.relpath(settings.jaw_path / 'visual.obj', ROOT)).as_posix(), rgbaColor=JAW_COLOR,
            physicsClientId=client)
    finally:
        os.chdir(previous)
    # Two independent sliding jaws on a vertically moving, fixed-base carriage.
    rotation = p.getQuaternionFromEuler([0, 0, math.radians(JAW_YAW_DEG)])
    body = p.createMultiBody(
        baseMass=GRIPPER_BASE_MASS, basePosition=[0, 0, settings.initial_gripper_z],
        linkMasses=[settings.jaw_carriage_mass] * 2,
        linkCollisionShapeIndices=[collision, collision],
        linkVisualShapeIndices=[visual, visual],
        linkPositions=[[0, -gap, 0], [0, gap, 0]],
        linkOrientations=[rotation, rotation],
        linkInertialFramePositions=[[0, 0, 0]] * 2,
        linkInertialFrameOrientations=[[0, 0, 0, 1]] * 2,
        linkParentIndices=[0, 0],
        linkJointTypes=[p.JOINT_PRISMATIC] * 2,
        linkJointAxis=[[1, 0, 0], [-1, 0, 0]],
        physicsClientId=client)
    for joint in range(2):
        p.changeDynamics(body, joint, lateralFriction=math.sqrt(settings.mu_contact), restitution=settings.restitution,
                         collisionMargin=settings.collision_margin, jointDamping=settings.jaw_damping,
                         physicsClientId=client)
    return body


class _Experiment:
    def __init__(self, client, force=INITIAL_FORCE, angle=INITIAL_ANGLE, offset_x=INITIAL_OFFSET_X,
                 *, settings=None, render=True, verbose=True):
        self.settings = settings or SimulationSettings()
        self.render = render
        self.verbose = verbose
        self.client = client
        self.force = force  # Limit per jaw, not the sum of both jaws.
        self.angle = angle
        self.offset_x = offset_x  # World X; jaws stay centred at X = 0.
        self.restart()

    def log(self, *args):
        if self.verbose:
            print(*args)

    def snapshot(self):
        """Числовые данные текущего шага, пригодные для JSON."""
        position, orientation = p.getBasePositionAndOrientation(self.part, physicsClientId=self.client)
        velocity, angular_velocity = p.getBaseVelocity(self.part, physicsClientId=self.client)
        jaw_positions = [list(p.getLinkState(
            self.gripper, j, computeForwardKinematics=True,
            physicsClientId=self.client)[0]) for j in range(2)]
        forces = [sum(c[9] for c in p.getContactPoints(
            self.gripper, self.part, linkIndexA=j, physicsClientId=self.client)) for j in range(2)]
        measured = self.rotation_reference is not None
        hold_at = self.lift_at + self.settings.lift_height / self.settings.lift_speed
        phase = ('approach' if not self.grip_engaged else 'hold' if self.elapsed >= hold_at
                 else 'lift' if self.elapsed >= self.lift_at else 'grip')
        return dict(
            time_s=self.elapsed, phase=phase, grip_engaged=self.grip_engaged,
            part_position_m=list(position), part_orientation_xyzw=list(orientation),
            part_velocity_m_s=list(velocity), part_angular_velocity_rad_s=list(angular_velocity),
            jaw_positions_m=jaw_positions, contact_forces_n=forces,
            relative_part_z_m=self.relative_part_z(),
            rotation_xyz_deg=list(self.rotation_deg) if measured else None,
            rotation_total_deg=math.sqrt(sum(v*v for v in self.rotation_deg)) if measured else None,
            rotation_max_abs_xyz_deg=list(self.max_rotation_deg) if measured else None,
            rotation_max_total_deg=self.max_rotation_total_deg if measured else None,
            sag_total_mm=self.sag_total_mm if measured else None,
            sag_lift_mm=self.sag_lift_mm if measured else None,
            sag_hold_mm=self.sag_hold_mm if self.lift_end_relative_z is not None else None,
        )

    def restart(self):
        p.resetSimulation(physicsClientId=self.client)
        p.setTimeStep(self.settings.time_step, physicsClientId=self.client)
        p.setPhysicsEngineParameter(numSolverIterations=self.settings.solver_iterations, enableFileCaching=ENABLE_FILE_CACHING, physicsClientId=self.client)
        p.setGravity(0, 0, -self.settings.gravity, physicsClientId=self.client)
        create_box(TABLE_HALF_EXTENTS, TABLE_POSITION, TABLE_MASS, TABLE_COLOR, self.client)
        self.part = load_part(self.client, self.angle, self.offset_x, self.settings)
        p.changeDynamics(self.part, -1, lateralFriction=math.sqrt(self.settings.mu_contact), restitution=self.settings.restitution,
                         collisionMargin=self.settings.collision_margin, physicsClientId=self.client)
        lo, hi = p.getAABB(self.part, physicsClientId=self.client)
        self.gap = max(abs(lo[1]), abs(hi[1])) + self.settings.initial_jaw_clearance
        self.gripper = create_gripper(self.gap, self.client, self.settings)
        self.initial_pose = initial_scene_pose(self.angle, self.offset_x, self.settings)
        part_friction = p.getDynamicsInfo(self.part, -1, physicsClientId=self.client)[1]
        self.log(f'Part lateralFriction = {part_friction:.6g}')
        for link, side in enumerate(('Left', 'Right')):
            jaw_friction = p.getDynamicsInfo(
                self.gripper, link, physicsClientId=self.client)[1]
            self.log(f'{side} jaw (link {link}) lateralFriction = {jaw_friction:.6g}; '
                  f'contact = {part_friction * jaw_friction:.6g}')
        self.elapsed = 0
        self.grip_engaged = False  # Latched until restart, even if the part falls.
        self.approach_positions = [0.0, 0.0]
        self.lift_at = math.inf
        self.label = -1
        self.result_label = -1
        self.rotation_label = -1
        self.sag_label = -1
        self.initial_relative_z = None
        self.lift_end_relative_z = None
        self.sag_total_mm = 0.0
        self.sag_lift_mm = 0.0
        self.sag_hold_mm = 0.0
        self.rotation_reference = None
        self.rotation_deg = [0.0, 0.0, 0.0]
        self.max_rotation_deg = [0.0, 0.0, 0.0]
        self.max_rotation_total_deg = 0.0
        self.result = None
        self.reason = None
        self.final_part_z = None
        self.steps = 0
        self.log(f'Restart: {self.force:.2f} N per jaw; angle {self.angle:g} deg; '
              f'X offset {self.offset_x * 1000:+.0f} mm')

    def step(self):
        contacts = [any(c[8] <= self.settings.touch_distance for c in p.getContactPoints(
            self.gripper, self.part, linkIndexA=j, physicsClientId=self.client))
            for j in range(2)]
        if not self.grip_engaged and all(contacts):
            self.grip_engaged = True
            self.lift_at = self.elapsed + self.settings.hold_delay
            self.log(f'Both jaws touched: force enabled; lift in {self.settings.hold_delay:g} s')
        lift = min(self.settings.lift_height, max(0, self.elapsed - self.lift_at) * self.settings.lift_speed)
        if self.rotation_reference is None and self.elapsed >= self.lift_at:
            self.rotation_reference = p.getBasePositionAndOrientation(
                self.part, physicsClientId=self.client)[1]
            self.initial_relative_z = self.relative_part_z()
        p.resetBasePositionAndOrientation(
            self.gripper, [0, 0, self.settings.initial_gripper_z + lift], [0, 0, 0, 1],
            physicsClientId=self.client)
        lift_speed = self.settings.lift_speed if 0 < lift < self.settings.lift_height else 0
        p.resetBaseVelocity(self.gripper, [0, 0, lift_speed], [0, 0, 0],
                            physicsClientId=self.client)
        for joint in range(2):
            if not self.grip_engaged:
                # No force-control motor during approach. Stop a touching jaw
                # while the other approaches. Contact detection still produces
                # passive collision impulses, as with any moving solid.
                if not contacts[joint]:
                    self.approach_positions[joint] = min(
                        self.gap - self.settings.min_jaw_center_distance,
                        self.approach_positions[joint] + self.settings.approach_speed * self.settings.time_step)
                p.resetJointState(self.gripper, joint,
                                  self.approach_positions[joint], targetVelocity=0,
                                  physicsClientId=self.client)
                p.setJointMotorControl2(self.gripper, joint, p.VELOCITY_CONTROL,
                                       targetVelocity=0, force=0,
                                       physicsClientId=self.client)
                continue
            travel = p.getJointState(self.gripper, joint, physicsClientId=self.client)[0]
            # Keep empty jaws from sliding through each other.
            velocity = self.settings.clamp_speed if travel < self.gap - self.settings.min_jaw_center_distance else 0
            p.setJointMotorControl2(
                self.gripper, joint, p.VELOCITY_CONTROL,
                targetVelocity=velocity, force=self.force, physicsClientId=self.client)
        p.stepSimulation(physicsClientId=self.client)
        self.elapsed += self.settings.time_step
        self.steps += 1
        if self.rotation_reference is not None and self.result is None:
            self.measure_rotation()
            self.measure_sag(lift >= self.settings.lift_height)
        hold_at = self.lift_at + self.settings.lift_height / self.settings.lift_speed
        if self.result is None:
            if self.elapsed >= hold_at + self.settings.result_hold_time:
                self.final_part_z = p.getBasePositionAndOrientation(
                    self.part, physicsClientId=self.client)[0][2]
                table_top_z = TABLE_POSITION[2] + TABLE_HALF_EXTENTS[2]
                self.finish(self.final_part_z > table_top_z + self.settings.dropped_center_height)
            elif not self.grip_engaged and self.elapsed > self.gap / self.settings.approach_speed + self.settings.approach_timeout_extra:
                self.finish(False, missed=True)
        if self.render and self.steps % UI_UPDATE_STEPS == 0:
            sag_text = ('SAG: waiting for lift' if self.initial_relative_z is None else
                        f'SAG mm | total {self.sag_total_mm:+.2f} | '
                        f'lift {self.sag_lift_mm:+.2f} | hold {self.sag_hold_mm:+.2f}')
            self.sag_label = p.addUserDebugText(
                sag_text, SAG_POSITION, textSize=SAG_TEXT_SIZE,
                textColorRGB=WAIT_COLOR, replaceItemUniqueId=self.sag_label,
                physicsClientId=self.client)
            rotation_status = ('WAITING FOR LIFT' if self.rotation_reference is None else 'ROTATION')
            current = '/'.join(f'{v:+.1f}' for v in self.rotation_deg)
            maxima = '/'.join(f'{v:.1f}' for v in self.max_rotation_deg)
            self.rotation_label = p.addUserDebugText(
                f'{rotation_status} | XYZ deg {current} | max abs {maxima} | '
                f'total max {self.max_rotation_total_deg:.1f}',
                ROTATION_POSITION, textSize=ROTATION_TEXT_SIZE,
                textColorRGB=WAIT_COLOR,
                replaceItemUniqueId=self.rotation_label, physicsClientId=self.client)
            loads = [sum(c[9] for c in p.getContactPoints(
                self.gripper, self.part, linkIndexA=j, physicsClientId=self.client))
                for j in range(2)]
            phase = ('APPROACH' if not self.grip_engaged else
                     'HOLD' if self.elapsed >= hold_at else
                     'LIFT' if self.elapsed >= self.lift_at else 'GRIP')
            if self.result is None:
                remaining = max(0, hold_at + self.settings.result_hold_time - self.elapsed)
                status = (f'HOLD: {remaining:.1f} s remaining' if phase == 'HOLD'
                          else f'{phase}: waiting for result')
                self.result_label = p.addUserDebugText(
                    status, RESULT_POSITION, textColorRGB=WAIT_COLOR,
                    textSize=WAIT_TEXT_SIZE, replaceItemUniqueId=self.result_label,
                    physicsClientId=self.client)
            self.label = p.addUserDebugText(
                f'{phase} | limit/jaw {self.force:.2f} N | contact {loads[0]:.2f}/{loads[1]:.2f} N | {self.angle:g} deg | X {self.offset_x * 1000:+.0f} mm',
                STATUS_POSITION, textSize=STATUS_TEXT_SIZE, replaceItemUniqueId=self.label,
                physicsClientId=self.client)

    def relative_part_z(self):
        """Высота центра детали относительно середины между центрами губок, м."""
        jaw_z = [p.getLinkState(self.gripper, j, computeForwardKinematics=True,
                               physicsClientId=self.client)[0][2] for j in range(2)]
        part_z = p.getBasePositionAndOrientation(self.part, physicsClientId=self.client)[0][2]
        return part_z - sum(jaw_z) / len(jaw_z)

    def measure_sag(self, lift_finished):
        # Положительное значение — центр опустился; отрицательное — поднялся.
        # Поворот детали также меняет высоту центра: это не чистое скольжение.
        relative_z = self.relative_part_z()
        self.sag_total_mm = (self.initial_relative_z - relative_z) * 1000
        if self.lift_end_relative_z is None and lift_finished:
            self.lift_end_relative_z = relative_z
        if self.lift_end_relative_z is None:
            self.sag_lift_mm = self.sag_total_mm
            self.sag_hold_mm = 0.0
        else:
            self.sag_lift_mm = (self.initial_relative_z - self.lift_end_relative_z) * 1000
            self.sag_hold_mm = (self.lift_end_relative_z - relative_z) * 1000

    def measure_rotation(self):
        orientation = p.getBasePositionAndOrientation(self.part, physicsClientId=self.client)[1]
        self.rotation_deg = rotation_delta_deg(self.rotation_reference, orientation)
        self.max_rotation_deg = [max(old, abs(new))
                                 for old, new in zip(self.max_rotation_deg, self.rotation_deg)]
        total = math.sqrt(sum(v*v for v in self.rotation_deg))
        self.max_rotation_total_deg = max(self.max_rotation_total_deg, total)

    def finish(self, success, missed=False):
        self.result = success
        self.reason = "held" if success else "no_grasp" if missed else "dropped"
        # Bullet's built-in font reliably supports Latin characters.
        text = ('SUCCESS: part held' if success else
                'FAILURE: no grasp' if missed else 'FAILURE: part dropped')
        if self.render:
            self.result_label = p.addUserDebugText(
                text, RESULT_POSITION,
                textColorRGB=SUCCESS_COLOR if success else FAILURE_COLOR,
                textSize=RESULT_TEXT_SIZE, replaceItemUniqueId=self.result_label,
                physicsClientId=self.client)
        self.log(text)
        if self.final_part_z is not None:
            self.log(f'Final part Z: {self.final_part_z:.4f} m; '
                  f'table top Z: {TABLE_POSITION[2] + TABLE_HALF_EXTENTS[2]:.4f} m')
        if self.rotation_reference is not None:
            self.log(f'Rotation XYZ max (deg): {self.max_rotation_deg}; '
                  f'total max: {self.max_rotation_total_deg:.2f}')
            self.log(f'Center sag (mm): total {self.sag_total_mm:+.3f}; '
                  f'lift {self.sag_lift_mm:+.3f}; hold {self.sag_hold_mm:+.3f}')


class GraspSimulation:
    """Импортируемый API: настройки при создании, один опыт на вызов simulate().

    force — Н на губку, angle — градусы. offset_x — м по X сцены (world_x)
    либо X фиксированной точки детали (placement_mode='part_point').
    render=False: DIRECT без sleep, но с неизменными time_step/solver_iterations.
    render=True: окно на время опыта, без обработки кнопок, в реальном времени.
    Полный перечень дополнительных настроек — поля SimulationSettings.
    Один экземпляр можно вызывать многократно; каждый опыт создаёт свой клиент.
    Из-за загрузки файлов через временную смену cwd вызовы выполняйте последовательно.
    """

    def __init__(self, *, time_step=DT, mu_contact=mu_contact,
                 approach_speed=APPROACH_SPEED, clamp_speed=CLAMP_SPEED,
                 hold_delay=HOLD_DELAY, lift_height=LIFT_HEIGHT,
                 lift_speed=LIFT_SPEED, result_hold_time=RESULT_HOLD_TIME,
                 **settings):
        self.settings = SimulationSettings(
            time_step=time_step, mu_contact=mu_contact,
            approach_speed=approach_speed, clamp_speed=clamp_speed,
            hold_delay=hold_delay, lift_height=lift_height,
            lift_speed=lift_speed, result_hold_time=result_hold_time, **settings)

    def simulate(self, force=INITIAL_FORCE, angle=INITIAL_ANGLE,
                 offset_x=INITIAL_OFFSET_X, *, render=False,
                 record_history=True, verbose=False):
        """Вернуть словарь: success, reason, final, history и настройки опыта.

        history содержит данные каждого шага. Без начавшегося подъёма
        просадка и повороты равны None. После завершения клиент закрывается.
        Закрытие окна пользователем прерывает вызов с RuntimeError.
        """
        for name, value in (('force', force), ('angle', angle), ('offset_x', offset_x)):
            if not math.isfinite(value) or (name == 'force' and value < 0):
                raise ValueError(f'Invalid {name}: {value}')
        client = p.connect(p.GUI if render else p.DIRECT)
        if client < 0:
            raise RuntimeError('Cannot connect to PyBullet')
        try:
            if render:
                p.configureDebugVisualizer(p.COV_ENABLE_GUI, SHOW_DEBUG_GUI, physicsClientId=client)
                p.resetDebugVisualizerCamera(
                    CAMERA_DISTANCE, CAMERA_YAW, CAMERA_PITCH, CAMERA_TARGET, physicsClientId=client)
            experiment = _Experiment(client, force, angle, offset_x,
                                     settings=self.settings, render=render, verbose=verbose)
            history = [experiment.snapshot()] if record_history else None
            while experiment.result is None:
                if not p.isConnected(client):
                    raise RuntimeError('Simulation window was closed before completion')
                experiment.step()
                if record_history:
                    history.append(experiment.snapshot())
                if render:
                    time.sleep(self.settings.time_step)
            final = experiment.snapshot()
            part_info = p.getDynamicsInfo(experiment.part, -1, physicsClientId=client)
            jaw_friction = [p.getDynamicsInfo(experiment.gripper, j, physicsClientId=client)[1]
                            for j in range(2)]
            settings = asdict(self.settings)
            settings['model_path'] = str(settings['model_path'])
            settings['jaw_path'] = str(settings['jaw_path'])
            return dict(
                success=experiment.result, reason=experiment.reason,
                simulated_time_s=experiment.elapsed, steps=experiment.steps,
                inputs=dict(force_n_per_jaw=force, angle_deg=angle, offset_x_m=offset_x),
                initial_pose=experiment.initial_pose,
                settings=settings, mass_kg=part_info[0],
                friction=dict(part=part_info[1], jaws=jaw_friction,
                              contacts=[part_info[1] * mu for mu in jaw_friction]),
                initial_relative_z_m=experiment.initial_relative_z,
                rotation_reference_xyzw=(list(experiment.rotation_reference)
                                         if experiment.rotation_reference is not None else None),
                lift_end_relative_z_m=experiment.lift_end_relative_z,
                lift_start_time_s=experiment.lift_at if experiment.grip_engaged else None,
                table_top_z_m=TABLE_POSITION[2] + TABLE_HALF_EXTENTS[2],
                final=final, history=history,
            )
        finally:
            if p.isConnected(client):
                p.disconnect(client)


def main():
    client = p.connect(p.GUI)
    if client < 0:
        raise RuntimeError('Не удалось открыть окно PyBullet')
    try:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, SHOW_DEBUG_GUI)
        p.resetDebugVisualizerCamera(CAMERA_DISTANCE, CAMERA_YAW, CAMERA_PITCH, CAMERA_TARGET)
        experiment = _Experiment(client)
        print(f'{chr(KEY_FORCE_DOWN).upper()}/{chr(KEY_FORCE_UP).upper()}: усилие ±{FORCE_STEP:g} Н. '
              f'{chr(KEY_ROTATE_LEFT).upper()}/{chr(KEY_ROTATE_RIGHT).upper()}: поворот ±{ANGLE_STEP_DEG:g}°. '
              f'{chr(KEY_OFFSET_UP).upper()}/{chr(KEY_OFFSET_DOWN).upper()}: сдвиг ±{OFFSET_STEP * 1000:g} мм. '
              f'Повтор: {KEY_RESTART} (код клавиши; 32 — пробел). '
              f'Выход: {KEY_EXIT} (код клавиши; 27 — Esc).')
        while p.isConnected(client):
            keys = p.getKeyboardEvents()
            pressed = lambda key: bool(keys.get(key, 0) & p.KEY_WAS_TRIGGERED)
            if pressed(KEY_EXIT):  # Esc
                break
            restart = pressed(KEY_RESTART)
            if pressed(KEY_FORCE_UP):
                experiment.force = round(min(MAX_FORCE, experiment.force + FORCE_STEP), FORCE_ROUND_DIGITS)
                restart = True
            if pressed(KEY_FORCE_DOWN):
                experiment.force = round(max(MIN_FORCE, experiment.force - FORCE_STEP), FORCE_ROUND_DIGITS)
                restart = True
            if pressed(KEY_ROTATE_LEFT):
                experiment.angle = (experiment.angle - ANGLE_STEP_DEG) % FULL_TURN_DEG
                restart = True
            if pressed(KEY_ROTATE_RIGHT):
                experiment.angle = (experiment.angle + ANGLE_STEP_DEG) % FULL_TURN_DEG
                restart = True
            if pressed(KEY_OFFSET_UP):
                experiment.offset_x = round(min(MAX_OFFSET_X, experiment.offset_x + OFFSET_STEP), OFFSET_ROUND_DIGITS)
                restart = True
            if pressed(KEY_OFFSET_DOWN):
                experiment.offset_x = round(max(MIN_OFFSET_X, experiment.offset_x - OFFSET_STEP), OFFSET_ROUND_DIGITS)
                restart = True
            if restart:
                experiment.restart()
            experiment.step()
            time.sleep(REALTIME_DELAY)
    finally:
        if p.isConnected(client):
            p.disconnect(client)


if __name__ == '__main__':
    main()


