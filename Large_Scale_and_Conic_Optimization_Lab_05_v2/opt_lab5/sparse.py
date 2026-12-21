"""Разреженные данные и циклы; математические обновления передаются из notebook."""
from time import perf_counter
import numpy as np


class MaxTree:
    """Дерево максимумов: O(n) памяти и построения, O(log n) изменения одного листа.

    Хранит численные ключи; при равенстве выбирается меньший исходный индекс.
    Корень читается за O(1). Массивы входа не изменяются.
    """

    def __init__(self, keys):
        """Создать дерево для конечного float-массива keys:(n,), n>=1."""
        keys = np.asarray(keys, dtype=float)
        if keys.ndim != 1 or not len(keys) or not np.isfinite(keys).all():
            raise ValueError('Нужен непустой конечный вектор ключей')
        self.n = len(keys)
        self.size = 1 << (self.n - 1).bit_length()
        self.keys = np.full(2*self.size, -np.inf)
        self.indices = np.arange(2*self.size, dtype=np.int64)
        self.indices[self.size:] = np.arange(self.size)
        self.keys[self.size:self.size+self.n] = keys
        for node in range(self.size-1, 0, -1):
            self._pull(node)

    def _pull(self, node):
        """Обновить внутренний узел node:int>=1 по двум дочерним узлам на месте."""
        left, right = 2*node, 2*node+1
        winner = left if (self.keys[left] > self.keys[right] or
                          (self.keys[left] == self.keys[right] and self.indices[left] < self.indices[right])) else right
        self.keys[node], self.indices[node] = self.keys[winner], self.indices[winner]

    def update(self, index, value):
        """Изменить лист index:int 0…n-1 на конечный value:float; вернуть None."""
        if not 0 <= index < self.n or not np.isfinite(value):
            raise ValueError('Неверный индекс или ключ')
        node = self.size + index
        self.keys[node] = value
        while node > 1:
            node //= 2
            self._pull(node)

    def maximum(self):
        """Вернуть (index:int, key:float) максимального листа, не изменяя дерево."""
        return int(self.indices[1]), float(self.keys[1])


class ProbabilitySampler:
    """Выбор из фиксированного распределения: O(n) подготовки, O(log n) на выбор."""

    def __init__(self, probabilities):
        """Копировать probabilities:(n,), конечные >=0, сумма>0; нормировать один раз."""
        p = np.asarray(probabilities, dtype=float)
        if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or np.any(p < 0) or p.sum() <= 0:
            raise ValueError('Нужны неотрицательные вероятности с положительной суммой')
        self.cdf = np.cumsum(p / p.sum())
        self.cdf[-1] = 1.

    def sample(self, rng):
        """Вернуть int 0…n-1; rng:np.random.Generator изменяет свой поток."""
        return int(np.searchsorted(self.cdf, rng.random(), side='right'))


def make_quadratic(n=4096, heterogeneous=False):
    """Создать фиксированные данные; n:int>=3, heterogeneous:bool.

    Возврат dict: n:int; z,w,d,Li:float(n,); L:float>0.
    z — аналитический минимум, d — циклические разности z; w — веса штрафа;
    Li,L — покоординатные константы и безопасная общая граница гладкости.
    При heterogeneous=True вес 1000 имеют индексы 0,20,40,…, остальные веса 1.
    Генератор случайности не используется. Массивы принадлежат результату.
    """
    if not isinstance(n, (int, np.integer)) or n < 3:
        raise ValueError('Нужно целое n>=3')
    i = np.arange(n)
    z = np.sin(2*np.pi*i/n) + .25*np.cos(14*np.pi*i/n)
    w = np.ones(n)
    if heterogeneous:
        w[::20] = 1000.
    return dict(n=int(n), z=z, w=w, d=np.roll(z, -1)-z, Li=2+w, L=float(4+w.max()))


def residuals(x, data):
    """Вернуть новые (r,q): два float(n,), для x:(n,) и data из make_quadratic.

    r_i=x_(i+1)-x_i-d_i; q_i=sqrt(w_i)*(x_i-z_i); индексы циклические.
    Аргументы не изменяются. ValueError при неверной форме или NaN/inf.
    """
    x = np.asarray(x, dtype=float)
    if x.shape != (data['n'],) or not np.isfinite(x).all():
        raise ValueError('Неверная форма x или неконечные координаты')
    return np.roll(x, -1)-x-data['d'], np.sqrt(data['w'])*(x-data['z'])


def objective(x, data):
    """Вернуть float F(x)>=0 для x:(n,), data из make_quadratic; входы не менять."""
    r, q = residuals(x, data)
    return float(.5*(r@r+q@q))


def run_sparse(gradient_fn, step_fn, update_fn, *, n=4096, heterogeneous=False,
               method='uniform', seed=0, passes=20, steps=None):
    """Запустить один метод с x0=0; callback реализуются в notebook.

    gradient_fn(x,data)->float(n,); step_fn(g_i,Li)->float;
    update_fn(state,i,delta,data)->None изменяет state на месте.
    state=dict(x,r,q,g:float(n,), f:float); другие ключи добавлять не нужно.
    method:'gd'/'uniform'/'weighted'/'greedy'/'scan'; seed:int>=0 управляет
    только выбором координат. n,heterogeneous — как make_quadratic.
    passes:int>=1: GD выполняет passes шагов, CD — passes*n; steps:int>=1
    заменяет число шагов для измерения задержки. Шаг GD=1/L.

    Возврат dict: method,str; seed,n:int; heterogeneous:bool; iterations:int(K,);
    work:int(K,) — число обновлённых координат; seconds:float(K,) — накопленное
    время оптимизации без диагностики; gap:float(K,) — непосредственно проверенная
    F-F*=F; cache_error,gradient_error:float(K,) — ошибки кэша; x:float(n,) —
    последняя точка; initialization_seconds,diagnostic_seconds:float;
    array_bytes:int — память постоянных ndarray, не пиковая память процесса.
    Для GD ошибки кэша равны 0: кэш при его шагах не используется.
    K<=passes+2 для основного опыта. Векторы на каждой итерации не копируются.
    Полные проверки выполняются только в контрольных точках вне секундомера.
    Статус расходимости/ошибки callback приводит к исключению, не к удалению опыта.
    """
    if method not in ('gd','uniform','weighted','greedy','scan') or passes < 1 or seed < 0:
        raise ValueError('Проверьте метод, passes и seed')
    started = perf_counter()
    data = make_quadratic(n, heterogeneous)
    x = np.zeros(n)
    r, q = residuals(x, data)
    g = np.asarray(gradient_fn(x, data), dtype=float)
    if g.shape != (n,) or not np.isfinite(g).all():
        raise ValueError('Градиент должен быть конечным вектором (n,)')
    state = dict(x=x, r=r, q=q, g=g.copy(), f=objective(x, data))
    tree = MaxTree(abs(g)) if method == 'greedy' else None
    sampler = ProbabilitySampler(data['Li']) if method == 'weighted' else None
    rng = np.random.default_rng(seed)
    init_time = perf_counter()-started
    total = int(steps if steps is not None else passes*(1 if method == 'gd' else n))
    if total < 1:
        raise ValueError('Нужно положительное число шагов')
    checkpoints = sorted(set([0, total] + list(range(1 if method == 'gd' else n, total,
                                                                  1 if method == 'gd' else n))))
    history = {k: [] for k in ('iterations','work','seconds','gap','cache_error','gradient_error')}
    elapsed, diagnostics = 0., 0.
    previous = 0
    for stop in checkpoints:
        tick = perf_counter()
        for _ in range(previous, stop):
            if method == 'gd':
                state['x'] -= gradient_fn(state['x'], data)/data['L']
            else:
                if method == 'uniform':
                    i = int(rng.integers(n))
                elif method == 'weighted':
                    i = sampler.sample(rng)
                elif method == 'greedy':
                    i = tree.maximum()[0]
                else:
                    i = int(np.argmax(abs(state['g'])))
                delta = float(step_fn(float(state['g'][i]), float(data['Li'][i])))
                update_fn(state, i, delta, data)
                if tree is not None:
                    for j in ((i-1)%n, i, (i+1)%n):
                        tree.update(j, abs(state['g'][j]))
        elapsed += perf_counter()-tick
        check = perf_counter()
        value = objective(state['x'], data)
        actual_g = gradient_fn(state['x'], data)
        if not np.isfinite(value) or not np.isfinite(actual_g).all():
            raise FloatingPointError('Неконечная функция или градиент')
        ce = 0. if method == 'gd' else abs(value-state['f'])
        ge = 0. if method == 'gd' else float(np.max(abs(actual_g-state['g'])))
        for key, item in dict(iterations=stop, work=stop*n if method=='gd' else stop,
                              seconds=elapsed, gap=value, cache_error=ce, gradient_error=ge).items():
            history[key].append(item)
        diagnostics += perf_counter()-check
        previous = stop
    arrays = [v for v in data.values() if isinstance(v,np.ndarray)]
    arrays += [v for v in state.values() if isinstance(v,np.ndarray)]
    if tree is not None:
        arrays += [tree.keys, tree.indices]
    if sampler is not None:
        arrays += [sampler.cdf]
    return dict(method=method, seed=seed, n=n, heterogeneous=heterogeneous,
                x=state['x'].copy(), initialization_seconds=init_time,
                diagnostic_seconds=diagnostics, array_bytes=sum(a.nbytes for a in arrays),
                **{k:np.asarray(v) for k,v in history.items()})


def sparse_suite(gradient_fn, step_fn, update_fn):
    """Вернуть dict режим→dict метод→list запусков run_sparse.

    Режимы 'uniform_weights'/'heterogeneous_weights'; n=4096, passes=20.
    GD и greedy запускаются один раз; uniform/weighted используют seed=0…9.
    Callback и формат запуска — как run_sparse. Входы callback не сохраняются
    между опытами, каждый опыт начинается с нуля. Печатается ход выполнения.
    """
    result = {}
    for hetero in (False,True):
        key = 'heterogeneous_weights' if hetero else 'uniform_weights'
        result[key] = {}
        for method in ('gd','uniform','weighted','greedy'):
            seeds = range(10) if method in ('uniform','weighted') else (0,)
            result[key][method] = [run_sparse(gradient_fn,step_fn,update_fn,
                                             heterogeneous=hetero,method=method,seed=s) for s in seeds]
            print(key, method, ':', len(result[key][method]), 'запусков', flush=True)
    return result


def scaling_suite(gradient_fn, step_fn, update_fn):
    """Вернуть list[dict] измерений для n=256,4096,65536 и четырёх методов.

    uniform/greedy/scan: 5000 шагов; gd:20; веса единичные, seed=0.
    Каждый dict: n,method,steps,seconds_per_step,initialization_seconds,
    diagnostic_seconds,array_bytes,final_gap. Результаты одного измерения времени
    не являются статистической гарантией. Callback — как run_sparse.
    """
    rows = []
    for n in (256,4096,65536):
        for method in ('gd','uniform','greedy','scan'):
            steps = 20 if method=='gd' else 5000
            r = run_sparse(gradient_fn,step_fn,update_fn,n=n,method=method,steps=steps)
            rows.append(dict(n=n,method=method,steps=steps,seconds_per_step=float(r['seconds'][-1]/steps),
                             initialization_seconds=r['initialization_seconds'],
                             diagnostic_seconds=r['diagnostic_seconds'],array_bytes=r['array_bytes'],
                             final_gap=float(r['gap'][-1])))
            print('Масштабирование:', n, method, flush=True)
    return rows
