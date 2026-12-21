"""Готовые циклы: получают математические операции из студенческого notebook."""
import numpy as np
from .envs import KeyMaze, Racetrack


def state_count(env, full=True):
    """Вернуть int числа строк Q, включая недостижимые сочетания и терминальные строки.

    env: KeyMaze/Racetrack; full: bool. Для неполного состояния одна строка
    на клетку. Недостижимые сочетания не включаются в статистику посещений.
    """
    return len(env.cells) * ((2 if isinstance(env, KeyMaze) else (env.vmax + 1)**2)
                             if full else 1)


def bind_encoder(env, encode_fn, full=True):
    """Связать студенческий кодировщик с картой; вернуть callable obs→int.

    encode_fn: encode_maze_state(obs,cell_ids,with_key) либо
    encode_race_state(obs,cell_ids,vmax,with_velocity). Проверяет диапазон int.
    Ни стратегия, ни обновление не получают скрытые признаки через info.
    """
    size = state_count(env, full)

    def encode(obs):
        """Вернуть проверенный индекс строки; ValueError при неверном типе/диапазоне."""
        s = (encode_fn(obs, env.cell_ids, full) if isinstance(env, KeyMaze)
             else encode_fn(obs, env.cell_ids, env.vmax, full))
        if not isinstance(s, (int, np.integer)) or not 0 <= s < size:
            raise ValueError(f'Кодировщик вернул {s!r}; нужен int от 0 до {size-1}')
        return int(s)
    return encode


def train_tabular(env, encode_fn, action_fn, update_fn, *, full=True, method='sarsa',
                  steps=50000, seed=0, epsilon=.1, step_size=.1, gamma=.99,
                  cap=200, checkpoints=(5000, 20000, 50000)):
    """Обучить новую нулевую таблицу; вернуть dict с собственными результатами.

    env: свежая среда; encode_fn: кодировщик из notebook; action_fn и update_fn:
    контракты epsilon_action и control_update из лабы 2. steps: бюджет переходов.
    cap: технический предел эпизода. SARSA использует реально выбранное next_a.
    При cap bootstrap считается от ПОСЛЕДНЕГО наблюдения до reset, не обнуляется.
    Даже последний переход бюджета обновляется как нетерминальный, если нет финиша.

    Результат: Q float(S,A), visits int(S,A), reward float(steps,),
    crashed bool(steps,), snapshots dict int→копия Q, seed int, steps int,
    full bool, method str. visits считает все обновления, сумма равна steps.
    Случайные потоки среды и стратегии раздельны. Входная среда изменяется.
    """
    if method not in ('sarsa', 'qlearning') or steps < 1 or cap < 1:
        raise ValueError('Проверьте method, steps, cap')
    encode = bind_encoder(env, encode_fn, full)
    Q = np.zeros((state_count(env, full), env.n_actions))
    visits = np.zeros_like(Q, dtype=int)
    rewards, crashes = np.empty(steps), np.zeros(steps, dtype=bool)
    snapshots = {}
    wanted = set(checkpoints) | {steps}
    rng = np.random.default_rng(seed + 10000000)
    obs, _ = env.reset(seed=seed)
    s = encode(obs)
    a = action_fn(Q, s, epsilon, rng)
    episode_steps = 0
    for t in range(steps):
        obs, r, done, truncated, info = env.step(a)
        ns = encode(obs)
        na = 0 if done else action_fn(Q, ns, epsilon, rng)
        update_fn(Q, s, a, r, ns, na, done, method, step_size, gamma)
        visits[s, a] += 1
        rewards[t], crashes[t] = r, info['crashed']
        episode_steps += 1
        if t + 1 in wanted:
            snapshots[t + 1] = Q.copy()
        if done or truncated or episode_steps >= cap:
            obs, _ = env.reset()
            s = encode(obs)
            a = action_fn(Q, s, epsilon, rng)
            episode_steps = 0
        else:
            s, a = ns, na
    return dict(Q=Q, visits=visits, reward=rewards, crashed=crashes,
                snapshots=snapshots, seed=seed, steps=steps, full=full, method=method)


def evaluate_tabular(env, Q, encode_fn, action_fn, *, full=True, epsilon=0.,
                     episodes=50, seed=1000000, cap=200, gamma=.99, trace=False):
    """Проверить фиксированную Q без обучения; вернуть dict массивов по эпизодам.

    env: свежая среда; Q: float(S,A); encode_fn/action_fn: функции notebook.
    epsilon: исследование ТОЛЬКО проверки; episodes: положительное число.
    Каждый эпизод имеет собственный seed+номер. Q передаётся стратегии только
    для чтения; в конце проверяется неизменность. Среда изменяется.

    success bool(E,), length int(E,), crashes int(E,), returns float(E,),
    discounted_returns float(E,): учитывают ВСЕ E эпизодов, включая cap.
    traces list: пуст при trace=False, иначе один dict на эпизод:
    obs int(T+1,D), actions int(T,), rewards float(T,), crash_cells int(C,2).
    В траектории crash→старт — сброс, не реальный пролёт через стену.
    epsilon float и seed int сохраняют условия проверки. cap не означает успех.
    """
    if episodes < 1 or cap < 1:
        raise ValueError('Нужны положительные episodes и cap')
    encode = bind_encoder(env, encode_fn, full)
    before = Q.copy()
    frozen = Q.copy()
    frozen.flags.writeable = False
    out = {k: np.zeros(episodes, dtype=d) for k, d in (
        ('success', bool), ('length', int), ('crashes', int),
        ('returns', float), ('discounted_returns', float))}
    out.update(traces=[], epsilon=float(epsilon), seed=int(seed))
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        rng = np.random.default_rng(seed + episode + 10000000)
        observations, actions, rewards, crash_cells = [obs], [], [], []
        for t in range(cap):
            a = action_fn(frozen, encode(obs), epsilon, rng)
            obs, r, done, truncated, info = env.step(a)
            out['returns'][episode] += r
            out['discounted_returns'][episode] += gamma**t * r
            out['crashes'][episode] += info['crashed']
            if trace:
                observations.append(obs)
                actions.append(a)
                rewards.append(r)
                if info['crashed']:
                    crash_cells.append(info['event_cell'])
            if done or truncated:
                break
        out['success'][episode], out['length'][episode] = done, t + 1
        if trace:
            out['traces'].append(dict(obs=np.asarray(observations, dtype=int),
                                     actions=np.asarray(actions, dtype=int),
                                     rewards=np.asarray(rewards),
                                     crash_cells=np.asarray(crash_cells, dtype=int).reshape(-1, 2)))
    if not np.array_equal(Q, before):
        raise AssertionError('Проверка не должна изменять Q')
    return out


def episode_summary(result):
    """Вернуть dict скалярных средних из evaluate_tabular, не меняя result.

    success_rate, mean_return, mean_discounted_return, mean_crashes, mean_length
    используют все эпизоды. mean_success_length — только успешные, NaN если
    успехов нет; n_success — их число. Это НЕ средние по обучающим seed.
    """
    success = result['success']
    return dict(success_rate=float(success.mean()), mean_return=float(result['returns'].mean()),
                mean_discounted_return=float(result['discounted_returns'].mean()),
                mean_crashes=float(result['crashes'].mean()), mean_length=float(result['length'].mean()),
                mean_success_length=(float(result['length'][success].mean()) if success.any() else np.nan),
                n_success=int(success.sum()))


def run_suite(task, encode_fn, action_fn, update_fn, *, runs=10, steps=None,
              p_fail=.1, representations=(True, False), methods=('sarsa', 'qlearning'),
              progress=True):
    """Выполнить заданную серию и вернуть dict конфигурация→list из runs запусков.

    task: 'maze'/'race'; кодировщик соответствует task. runs>=2, seed=0…runs-1.
    steps=None: 50000 для maze, 100000 для race. Базовые α=.1, γ=.99, ε=.1.
    Для отладки меньший steps разрешён, но это НЕ обязательный полный эксперимент.
    representations: последовательность bool, какие представления сравнивать.
    Ключи результата: 'sarsa/full', 'sarsa/position', 'qlearning/full', ...
    Каждый запуск: результат train_tabular + validation dict бюджет→summary
    (20 эпизодов, ε=0, seed≥50000), test dict ε→evaluate_tabular
    (50 эпизодов, ε=0/.1, seed≥1000000), p_fail float либо None.
    Для итоговых тестов и промежуточных проверок независимые потоки от обучения.
    Повторный вызов обучает заново; варианты p_fail=.1 переиспользуйте из базы.
    """
    if task not in ('maze', 'race') or runs < 2:
        raise ValueError("Нужны task='maze'/'race', runs>=2")
    steps = steps or (50000 if task == 'maze' else 100000)
    checkpoints = (5000, 20000, 50000) if task == 'maze' else (10000, 50000, 100000)
    checkpoints = tuple(t for t in checkpoints if t <= steps)
    cap = 200 if task == 'maze' else 300

    def factory():
        """Создать независимую среду нужного типа; кэш содержит только геометрию."""
        return KeyMaze() if task == 'maze' else Racetrack(p_fail=p_fail)

    out = {}
    for full in representations:
        for method in methods:
            key = method + ('/full' if full else '/position')
            out[key] = []
            for seed in range(runs):
                run = train_tabular(factory(), encode_fn, action_fn, update_fn,
                                    full=full, method=method, steps=steps, seed=seed,
                                    cap=cap, checkpoints=checkpoints)
                run['validation'] = {
                    t: episode_summary(evaluate_tabular(factory(), q, encode_fn, action_fn,
                        full=full, episodes=20, seed=50000+seed*1000+j*100, cap=cap))
                    for j, (t, q) in enumerate(run['snapshots'].items())}
                run['test'] = {eps: evaluate_tabular(factory(), run['Q'], encode_fn, action_fn,
                              full=full, epsilon=eps, seed=1000000+seed*1000, cap=cap)
                               for eps in (0., .1)}
                run['p_fail'] = p_fail if task == 'race' else None
                out[key].append(run)
                if progress:
                    print(f'{task}, {key}, p_fail={run["p_fail"]}, seed={seed}: готово', flush=True)
    return out


def suite_table(suite, epsilon=0.):
    """Вернуть list[dict] сводки: один ряд на конфигурацию, средние и SEM по seed.

    Для каждой метрики из episode_summary: имя — среднее по обученным моделям,
    имя+'_sem' — стандартная ошибка (ddof=1). Для mean_success_length NaN-модели
    пропускаются, и n_length_runs сообщает их фактическое число; это условная
    метрика. Нет успехов → NaN, один запуск → SEM=NaN. n_success не усредняется.
    """
    rows = []
    for label, runs in suite.items():
        stats = [episode_summary(run['test'][epsilon]) for run in runs]
        row = dict(configuration=label, epsilon=epsilon, runs=len(runs))
        for metric in stats[0]:
            if metric == 'n_success':
                continue
            values = np.array([s[metric] for s in stats])
            values = values[np.isfinite(values)]
            row[metric] = float(values.mean()) if len(values) else np.nan
            row[metric+'_sem'] = float(values.std(ddof=1)/np.sqrt(len(values))) if len(values)>1 else np.nan
            if metric == 'mean_success_length':
                row['n_length_runs'] = len(values)
        rows.append(row)
    return rows
