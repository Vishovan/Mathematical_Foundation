"""Готовые данные и диагностика задачи оптимальной остановки; стратегии пишет студент."""
from itertools import permutations
import numpy as np


def relative_ranks(orders):
    """Вернуть int64 (M,N): ранг текущего кандидата среди уже встреченных.

    orders: целочисленная матрица (M,N), каждая строка — перестановка 1…N.
    Ранг 1 означает лучшего. Столбец t использует только префикс до t включительно.
    """
    orders = np.asarray(orders)
    if orders.ndim != 2 or min(orders.shape) < 1:
        raise ValueError("Нужна непустая матрица (M,N)")
    if not np.array_equal(np.sort(orders, axis=1),
                          np.broadcast_to(np.arange(1, orders.shape[1]+1), orders.shape)):
        raise ValueError("Каждая строка должна быть перестановкой 1…N")
    ranks = np.empty(orders.shape, dtype=np.int64)
    for t in range(orders.shape[1]):
        ranks[:, t] = (orders[:, :t+1] <= orders[:, t, None]).sum(axis=1)
    return ranks


def make_secretary_sample(n=100, trials=10000, seed=20260916):
    """Вернуть dict с orders и relative: два массива int64 формы (trials,n).

    n,trials: положительные целые. seed: seed NumPy. Строки независимы;
    orders — итоговые ранги для симулятора/проверки, relative — наблюдения агента.
    Одну выборку можно использовать для парного сравнения разных стратегий.
    """
    if int(n) != n or int(trials) != trials or n < 1 or trials < 1:
        raise ValueError("n и trials должны быть положительными целыми")
    rng = np.random.default_rng(seed)
    orders = np.array([rng.permutation(np.arange(1, n+1)) for _ in range(trials)])
    return {"orders": orders, "relative": relative_ranks(orders)}


def summarize_choices(chosen_rank, chosen_step, top_k, n):
    """Вернуть словарь показателей; подробные форматы приведены ниже.

    chosen_rank,chosen_step: int (M,), 0 означает отсутствие выбора; иначе
    ранг 1…n и момент 1…n соответственно. top_k: int 1…n, n>=1.
    Результат: chosen_rank/chosen_step — копии входов; success: bool (M,);
    success_rate/no_choice_rate: float; ci95: float (2,), интервал Уилсона
    с z=1.96; mean_selected_rank: float среди сделанных выборов, NaN если их нет.
    Успех считается по ВСЕМ M опытам, не условно на состоявшийся выбор.
    """
    rank, step = np.asarray(chosen_rank), np.asarray(chosen_step)
    if rank.ndim != 1 or rank.size == 0 or rank.shape != step.shape:
        raise ValueError("Нужны два непустых массива одинаковой формы (M,)")
    if int(top_k) != top_k or not 1 <= top_k <= n:
        raise ValueError("Нужно 1<=top_k<=n")
    if np.any((rank < 0) | (rank > n) | (step < 0) | (step > n)):
        raise ValueError("Ранги и моменты вне диапазона")
    if np.any((rank == 0) != (step == 0)):
        raise ValueError("Отсутствие выбора обозначается двумя нулями")
    success = (rank > 0) & (rank <= top_k)
    m, p, z = len(rank), float(success.mean()), 1.96
    denominator = 1+z*z/m
    center = (p+z*z/(2*m))/denominator
    half = z*np.sqrt(p*(1-p)/m+z*z/(4*m*m))/denominator
    return dict(chosen_rank=rank.copy(), chosen_step=step.copy(), success=success,
                success_rate=p, no_choice_rate=float(np.mean(rank == 0)),
                ci95=np.clip([center-half, center+half], 0, 1),
                mean_selected_rank=float(rank[rank > 0].mean()) if np.any(rank > 0) else float("nan"))


def threshold_sweep(simulate_fn, decision_fn, sample, top_ks=(1, 2, 3)):
    """Вернуть показатели всех порогов r=0…N на одних и тех же перестановках.

    simulate_fn(sample,skip,top_k,decision_fn)->dict как summarize_choices;
    decision_fn(t,relative_rank,skip)->bool (M,), t нумеруется с 1.
    sample: dict из make_secretary_sample; top_ks: последовательность допустимых k.
    Результат: thresholds int (N+1,), top_ks int (K,), success_rate (K,N+1),
    ci95 (K,N+1,2), no_choice_rate (N+1,), chosen_rank/chosen_step (N+1,M).
    Выбор не зависит от критерия k: меняется только оценка одного исхода.
    """
    n = sample["orders"].shape[1]
    selections = [simulate_fn(sample, r, 1, decision_fn) for r in range(n+1)]
    reports = [[summarize_choices(v["chosen_rank"], v["chosen_step"], k, n)
                for v in selections] for k in top_ks]
    return dict(thresholds=np.arange(n+1), top_ks=np.asarray(top_ks),
                success_rate=np.array([[v["success_rate"] for v in row] for row in reports]),
                ci95=np.array([[v["ci95"] for v in row] for row in reports]),
                no_choice_rate=np.array([v["no_choice_rate"] for v in selections]),
                chosen_rank=np.array([v["chosen_rank"] for v in selections]),
                chosen_step=np.array([v["chosen_step"] for v in selections]))


def exact_threshold_probabilities(simulate_fn, decision_fn, n=7):
    """Вернуть float (min(3,n),n+1): точные доли успеха по всем N! порядкам.

    Строки соответствуют k=1…min(3,n), столбцы — пропускаемым r=0…n.
    Разрешены n=1…7, иначе ValueError во избежание факториального роста.
    Используются студенческие функции: результат нужно независимо сверить
    с формулой топ-1 и ручным разбором малых n. Здесь нет статистической ошибки.
    """
    if int(n) != n or not 1 <= n <= 7:
        raise ValueError("Полный перебор ограничен n=1…7")
    orders = np.array(list(permutations(range(1, n+1))))
    return threshold_sweep(simulate_fn, decision_fn,
                           {"orders": orders, "relative": relative_ranks(orders)},
                           tuple(range(1, min(3, n)+1)))["success_rate"]
