"""Небольшие табличные среды. Геометрия готова; признаки состояния выбирает студент."""
from functools import lru_cache
import numpy as np

MAZE = (
    "###########", "#K.....D.G#", "###.##.####", "#S.....####", "###########",
)
MOVE = ((-1, 0), (0, 1), (1, 0), (0, -1))
ACCEL = tuple((ax, ay) for ax in (-1, 0, 1) for ay in (-1, 0, 1))


class KeyMaze:
    """Лабиринт: obs=(row, col, key), строки вниз, столбцы вправо.

    cell_ids: dict (row,col)→int, индексы всех 17 проходимых клеток.
    n_actions=4: вверх, вправо, вниз, влево. Ключ не расходуется.
    """

    def __init__(self):
        """Создать карту и таблицу индексов клеток; для начала эпизода вызвать reset."""
        self.cells = tuple((r, c) for r, row in enumerate(MAZE)
                           for c, ch in enumerate(row) if ch != '#')
        self.cell_ids = {p: i for i, p in enumerate(self.cells)}
        self.n_actions = 4
        self.start = next(p for p in self.cells if MAZE[p[0]][p[1]] == 'S')
        self.goal = next(p for p in self.cells if MAZE[p[0]][p[1]] == 'G')
        self.obs = None
        self.terminated = False

    def reset(self, seed=None):
        """Вернуть ((row,col,0), {}); seed принят для единого интерфейса, случайности нет."""
        self.obs = (*self.start, 0)
        self.terminated = False
        return self.obs, {}

    def transition(self, obs, action):
        """Чистый переход модели: (tuple[int,int,int], int)→tuple[int,int,int].

        Доступен для диагностики и ручных проверок, НЕ для выбора действия агентом.
        Стена/закрытая дверь оставляют на месте. В терминале переход запрещён.
        """
        if action not in range(4) or obs[:2] == self.goal:
            raise ValueError('Недопустимое действие или терминальное состояние')
        r, c, key = obs
        dr, dc = MOVE[action]
        rr, cc = r + dr, c + dc
        ch = MAZE[rr][cc]
        if ch == '#' or (ch == 'D' and not key):
            return tuple(obs)
        return rr, cc, int(key or ch == 'K')

    def step(self, action):
        """Вернуть (obs, -1.0, terminated, False, info).

        obs: tuple(row,col,key), key∈{0,1}; terminated: bool, вход в G.
        info={'crashed': False}. Лимит шагов задаёт готовый цикл, а не среда.
        После terminated необходим reset. Обновляет внутреннее obs.
        """
        if self.obs is None or self.terminated:
            raise RuntimeError('Сначала вызовите reset')
        self.obs = self.transition(self.obs, action)
        self.terminated = self.obs[:2] == self.goal
        return self.obs, -1.0, self.terminated, False, {'crashed': False}


def segment_event(position, velocity, road, finish):
    """Проверить весь отрезок движения, вернуть (kind, cell).

    position,velocity: пары int; компоненты velocity неотрицательны.
    road,finish: множества (x,y), клетки — закрытые квадраты со стороной 1.
    kind: 'move', 'crash' или 'finish'; cell: конечная клетка либо клетка
    первого события. Касание угла стены считается столкновением. При равном
    времени события crash приоритетнее finish. После раннего финиша остаток
    отрезка не проверяется. Функция не изменяет аргументы.
    """
    x, y = position
    vx, vy = velocity
    events = []
    for xx in range(x, x + vx + 1):
        for yy in range(y, y + vy + 1):
            enter, leave = 0., 1.
            for p, v, center in ((x, vx, xx), (y, vy, yy)):
                if v == 0:
                    if abs(p - center) > .5:
                        leave = -1.
                        break
                else:
                    enter = max(enter, (center - .5 - p) / v)
                    leave = min(leave, (center + .5 - p) / v)
            if enter > leave + 1e-12:
                continue
            cell = xx, yy
            if cell not in road:
                events.append((round(enter, 12), 0, cell))
            elif cell in finish:
                events.append((round(enter, 12), 1, cell))
    if events:
        _, priority, cell = min(events)
        return ('crash' if priority == 0 else 'finish'), cell
    return 'move', (x + vx, y + vy)


@lru_cache(maxsize=4)
def _race_geometry(vmax):
    """Кэш неизменяемой геометрии для vmax: клетки и переходы до случайного reset."""
    cells = tuple((x, y) for y in range(1, 11) for x in range(1, 11)
                  if x <= 3 or y >= 8)
    road = frozenset(cells)
    finish = frozenset((10, y) for y in (8, 9, 10))
    transitions = {}
    for pos in cells:
        if pos in finish:
            continue
        for vx in range(vmax + 1):
            for vy in range(vmax + 1):
                for a, (ax, ay) in enumerate(ACCEL):
                    nv = min(vmax, max(0, vx + ax)), min(vmax, max(0, vy + ay))
                    transitions[(*pos, vx, vy), a] = (*segment_event(pos, nv, road, finish), nv)
    return cells, road, finish, transitions


class Racetrack:
    """Г-образная трасса: obs=(x,y,vx,vy), x вправо, y вверх.

    cell_ids: dict (x,y)→int, 51 клетка; n_actions=9, порядок задан ACCEL.
    Все действия допустимы, скорости обрезаются в [0,vmax], стоять разрешено.
    """

    def __init__(self, p_fail=.1, vmax=3):
        """Создать трассу; p_fail∈[0,1], vmax — целое 1…4; reset задаёт seed."""
        if not 0 <= p_fail <= 1 or vmax not in (1, 2, 3, 4):
            raise ValueError('Нужны p_fail∈[0,1] и vmax∈{1,2,3,4}')
        self.p_fail, self.vmax = float(p_fail), int(vmax)
        self.cells, self.road, self.finish, self._transitions = _race_geometry(vmax)
        self.cell_ids = {p: i for i, p in enumerate(self.cells)}
        self.n_actions = 9
        self.rng = np.random.default_rng()
        self.obs = None
        self.terminated = False

    def _start(self):
        """Выбрать одну из трёх стартовых клеток равновероятно с нулевой скоростью."""
        return int(self.rng.integers(1, 4)), 1, 0, 0

    def reset(self, seed=None):
        """Вернуть (obs, {}), obs: tuple[int,int,int,int].

        При seed!=None перезапустить генератор среды; иначе продолжить его поток.
        Обнуляет скорости и снимает признак завершённого эпизода.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.obs, self.terminated = self._start(), False
        return self.obs, {}

    def step(self, action):
        """Вернуть (obs, reward, terminated, False, info), изменив внутреннее состояние.

        action: int 0…8, ускорение ACCEL[action]. С вероятностью p_fail обе
        компоненты ускорения заменяются нулями, прежняя скорость сохраняется.
        reward: float, -25 при crash (НЕ -26), иначе -1, включая финиш.
        crash возвращает на случайный старт и НЕ завершает эпизод.
        info: crashed(bool), acceleration_failed(bool), event_cell(tuple[int,int]).
        event_cell — точка события для графика; политика не использует info.
        terminated означает только финиш; после него необходим reset.
        """
        if self.obs is None or self.terminated:
            raise RuntimeError('Сначала вызовите reset')
        if action not in range(9):
            raise ValueError('Действие должно быть целым 0…8')
        failed = self.rng.random() < self.p_fail
        kind, cell, nv = self._transitions[self.obs, 4 if failed else int(action)]
        crashed = kind == 'crash'
        self.obs = self._start() if crashed else (*cell, *nv)
        self.terminated = kind == 'finish'
        return self.obs, (-25. if crashed else -1.), self.terminated, False, {
            'crashed': crashed, 'acceleration_failed': bool(failed), 'event_cell': cell,
        }
