"""Табличные среды без тяжёлых зависимостей."""
import numpy as np

class Corridor:
    """Коридор: действие 0 — стоять, 1 — вправо; награда 1 за вход в L."""

    def __init__(self, length=5):
        """Создать коридор с length нетерминальными состояниями и терминалом length."""
        self.length = int(length)
        self.n_states, self.n_actions = self.length + 1, 2
        self.state = 0

    def reset(self, seed=None):
        """Вернуть (0, {}); seed принят для совместимости, среда детерминирована."""
        self.state = 0
        return self.state, {}

    def step(self, action):
        """Принять int 0/1; вернуть (int, float, bool, False, dict).

        В терминале повторный step запрещён. Награда при входе в терминал
        начисляется сразу, без дополнительного множителя gamma.
        """
        if action not in (0, 1) or self.state == self.length:
            raise ValueError("Недопустимое действие или step после терминала")
        self.state += int(action)
        done = self.state == self.length
        return self.state, float(done), done, False, {}


class Cliff:
    """Сетка 4x12; состояния row*12+col, действия вверх/вправо/вниз/влево."""

    def __init__(self):
        """Создать среду со стартом 36, целью 47 и обрывом 37…46."""
        self.n_states, self.n_actions = 48, 4
        self.state = 36

    def reset(self, seed=None):
        """Вернуть (36, {}); seed не влияет на детерминированные переходы."""
        self.state = 36
        return self.state, {}

    def step(self, action):
        """Вернуть (state, reward, terminated, False, {'fell': bool}).

        Обычный переход, включая вход в цель: -1. Обрыв: -100 и возврат
        на старт, но НЕ конец эпизода. Выход за границу оставляет на месте.
        """
        if action not in range(4) or self.state == 47:
            raise ValueError("Недопустимое действие или терминальное состояние")
        r, c = divmod(self.state, 12)
        dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][action]
        r, c = np.clip(r + dr, 0, 3), np.clip(c + dc, 0, 11)
        dest = int(r * 12 + c)
        fell = 37 <= dest <= 46
        self.state = 36 if fell else dest
        return self.state, -100.0 if fell else -1.0, self.state == 47, False, {"fell": fell}
