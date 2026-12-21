"""Визуализации с явными единицами, состояниями и смыслом неопределённости."""
import numpy as np
import matplotlib.pyplot as plt
from .envs import KeyMaze, Racetrack, MAZE, MOVE, ACCEL
from .experiments import bind_encoder, suite_table


def plot_learning(suite, metric='success_rate'):
    """Вернуть Figure: validation-метрика по бюджетам, среднее ±1.96 SEM по seed.

    suite: результат run_suite; metric: ключ episode_summary, по умолчанию
    success_rate. Это приближённый 95% интервал среднего, не разброс заездов
    и не одновременный интервал всей кривой. Для долей границы не обрезаются.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, runs in suite.items():
        x = sorted(runs[0]['validation'])
        values = np.array([[run['validation'][t][metric] for t in x] for run in runs])
        mean = values.mean(0)
        half = 1.96*values.std(0, ddof=1)/np.sqrt(len(values))
        ax.plot(x, mean, marker='o', label=label)
        ax.fill_between(x, mean-half, mean+half, alpha=.15)
    ax.set(xlabel='Переходы обучения', ylabel=metric,
           title='Промежуточная проверка: ε=0; среднее ±1.96 SEM по seed')
    ax.legend()
    return fig


def plot_training(suite, block=1000):
    """Вернуть Figure с наградой на переход и crash на 1000 переходов обучения.

    suite: run_suite; block: положительное int, размер неперекрывающегося блока.
    Незавершённый последний блок пропускается; подпись сообщает block.
    Линии — средние по seed, полосы ±1.96 SEM по seed. Награда без дисконта.
    """
    if block < 1:
        raise ValueError('block должен быть положительным')
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for label, runs in suite.items():
        n = runs[0]['steps']//block*block
        if not n:
            continue
        x = np.arange(1, n//block+1)*block
        for ax, field, scale in zip(axes, ('reward', 'crashed'), (1, 1000)):
            values = np.array([run[field][:n].reshape(-1, block).mean(1)*scale for run in runs])
            mean = values.mean(0)
            half = 1.96*values.std(0, ddof=1)/np.sqrt(len(runs))
            ax.plot(x, mean, label=label)
            ax.fill_between(x, mean-half, mean+half, alpha=.12)
    for ax, title in zip(axes, ('Средняя награда на переход', 'Столкновения на 1000 переходов')):
        ax.set(xlabel='Переходы обучения', ylabel=title, title=f'{title}; блок {block}')
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def print_summary(suite, epsilon=0.):
    """Напечатать компактную итоговую таблицу и вернуть строки suite_table.

    Числа после ± — 1.96 SEM по обученным моделям; L|успех условно по успехам,
    nL — число моделей с хотя бы одним успехом. Все прочие показатели включают
    неудачи. Полную таблицу со средним L и знаменателями возвращает функция.
    """
    rows = suite_table(suite, epsilon)
    print(f'Итоговая проверка ε={epsilon}; среднее ±1.96 SEM по seed')
    print('Конфигурация | успех | G без дисконта | G с дисконтом | crash/эпизод | L|успех | nL')
    for row in rows:
        values = [f'{row[k]:.3f} ± {1.96*row[k+"_sem"]:.3f}' for k in (
            'success_rate', 'mean_return', 'mean_discounted_return', 'mean_crashes', 'mean_success_length')]
        print(row['configuration'], *values, row['n_length_runs'], sep=' | ')
    return rows


def draw_environment(env, ax=None):
    """Нарисовать карту KeyMaze/Racetrack и вернуть Axes; входную среду не менять."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    if isinstance(env, KeyMaze):
        grid = np.array([[ch != '#' for ch in row] for row in MAZE], dtype=float)
        ax.imshow(grid, cmap='gray', vmin=0, vmax=1, origin='upper')
        for r, c in env.cells:
            ch = MAZE[r][c]
            if ch in 'SKDG':
                ax.text(c, r, ch, ha='center', va='center', color='tab:red', weight='bold')
        ax.set(xlabel='Столбец (вправо)', ylabel='Строка (вниз)')
    else:
        grid = np.zeros((12, 12))
        for x, y in env.cells:
            grid[y, x] = 1
        ax.imshow(grid, cmap='gray', vmin=0, vmax=1, origin='lower')
        for x in (1, 2, 3):
            ax.text(x, 1, 'S', ha='center', va='center', color='tab:blue')
        for x, y in env.finish:
            ax.text(x, y, 'G', ha='center', va='center', color='tab:green')
        ax.set(xlabel='x (вправо)', ylabel='y (вверх)')
    ax.set_aspect('equal')
    ax.grid(False)
    return ax


def plot_policy(env, Q, encode_fn, *, full=True, feature=None, visits=None):
    """Вернуть Figure карты действий для заданного среза состояния.

    feature: key=0/1 для maze, (vx,vy) для race; None выбирает 0 или (0,0).
    full=False игнорирует этот
    признак ТОЛЬКО при кодировании. Q float(S,A), visits int(S,A) необязательно.
    Без посещений клетка обозначена '·'. Терминал/физически невозможные сочетания
    (K или D без ключа) не получают стрелок. Ничья Q: первое действие только
    для рисунка; при обучении и проверке ничьи разрешаются случайно.
    Стрелки race показывают УСКОРЕНИЕ, не скорость или следующее перемещение.
    Символ ○ означает нулевое ускорение, не обязательно остановку автомобиля.
    """
    if feature is None:
        feature = 0 if isinstance(env, KeyMaze) else (0, 0)
    encode = bind_encoder(env, encode_fn, full)
    fig, ax = plt.subplots(figsize=(8, 4))
    draw_environment(env, ax)
    for cell in env.cells:
        if isinstance(env, KeyMaze):
            r, c = cell
            if cell == env.goal or (feature == 0 and MAZE[r][c] in 'KD'):
                continue
            obs, xy = (*cell, int(feature)), (c, r)
        else:
            if cell in env.finish:
                continue
            obs, xy = (*cell, *feature), cell
        s = encode(obs)
        if visits is not None and visits[s].sum() == 0:
            ax.text(*xy, '·', ha='center', va='center', color='tab:blue')
            continue
        a = int(Q[s].argmax())
        if isinstance(env, KeyMaze):
            dy, dx = MOVE[a]
        else:
            dx, dy = ACCEL[a]
        if dx == dy == 0:
            ax.text(*xy, '○', ha='center', va='center', color='tab:blue')
        else:
            ax.arrow(*xy, .25*dx, .25*dy, width=.025, head_width=.15, color='tab:blue')
    ax.set_title(f'Стратегия: {"полное" if full else "только положение"}; срез {feature}\n'
                 'Первая ничья Q на рисунке; · — нет посещений' +
                 ('; ○ — нулевое ускорение' if isinstance(env, Racetrack) else ''))
    return fig


def plot_trajectory(env, trace):
    """Вернуть Figure одного заезда/маршрута из evaluate_tabular(trace=True).

    maze: цвет по key; race: цвет по модулю скорости. Отрезки возврата после
    crash не соединяются. Красные × обозначают клетки столкновения, а не reset.
    Это один иллюстративный эпизод, не оценка среднего качества.
    """
    obs, rewards = trace['obs'], trace['rewards']
    fig, ax = plt.subplots(figsize=(8, 5))
    draw_environment(env, ax)
    maze = isinstance(env, KeyMaze)
    xy = obs[:, [1, 0]] if maze else obs[:, :2]
    colors = obs[:, 2] if maze else np.linalg.norm(obs[:, 2:], axis=1)
    for t, reward in enumerate(rewards):
        if reward != -25:
            ax.plot(xy[t:t+2, 0], xy[t:t+2, 1], color='tab:blue', alpha=.35)
    dots = ax.scatter(xy[:, 0], xy[:, 1], c=colors, cmap='viridis', s=30)
    fig.colorbar(dots, ax=ax, label='Наличие ключа' if maze else 'Модуль скорости (клетки/шаг)')
    crash_cells = trace['crash_cells']
    if len(crash_cells):
        ax.scatter(crash_cells[:, 0], crash_cells[:, 1], marker='x', c='red', label='Столкновение')
        ax.legend()
    ax.set_title(f'Один эпизод, {len(rewards)} шагов; сумма наград {rewards.sum():g}')
    return fig


def plot_crashes(env, traces):
    """Вернуть Figure карты числа столкновений из списка trace (не вероятностей).

    env: Racetrack; traces: list из evaluate_tabular(trace=True). Размер
    маркера пропорционален числу событий, цвет и подписи показывают счётчик.
    Для сравнения карт нужно одинаковое число эпизодов и указание их длин.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    draw_environment(env, ax)
    cells = [tuple(cell) for trace in traces for cell in trace['crash_cells']]
    if cells:
        unique, counts = np.unique(cells, axis=0, return_counts=True)
        points = ax.scatter(unique[:, 0], unique[:, 1], s=30+10*counts,
                            c=counts, cmap='Reds', edgecolors='red')
        fig.colorbar(points, ax=ax, label='Число столкновений')
        for cell, count in zip(unique, counts):
            ax.text(*cell, str(count), ha='center', va='center')
    ax.set_title(f'Столкновения: {len(cells)} событий в {len(traces)} эпизодах')
    return fig


def plot_noise(noise_suites, metric='success_rate', epsilon=0.):
    """Вернуть Figure влияния p_fail; noise_suites: dict float→suite полных состояний.

    metric: ключ suite_table; epsilon: режим итоговой проверки. Каждая точка
    получена ПОСЛЕ нового обучения, .1 берётся из базовой серии. Среднее ±1.96 SEM.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    probabilities = sorted(noise_suites)
    for method in ('sarsa/full', 'qlearning/full'):
        rows = [next(r for r in suite_table(noise_suites[p], epsilon)
                     if r['configuration'] == method) for p in probabilities]
        ax.errorbar(probabilities, [r[metric] for r in rows],
                    yerr=[1.96*r[metric+'_sem'] for r in rows], marker='o', capsize=4, label=method)
    ax.set(xlabel='Вероятность отказа ускорения p_fail', ylabel=metric,
           title=f'Полное состояние; переобучение; ε проверки={epsilon}')
    ax.legend()
    return fig
