"""Эксперименты с бандитами и табличным обучением."""
import numpy as np
import matplotlib.pyplot as plt
from .envs import Corridor, Cliff

def plot_band(values, title, ylabel, x=None, ax=None):
    """Построить среднее и ±1.96 SEM; вернуть Axes.

    values : float (R,T), независимые запуски × точки наблюдения.
    x : (T,), по умолчанию 1…T. Полоса — приближённый 95% интервал среднего,
    не интервал отдельных траекторий; R>=2 для оценки неопределённости.
    """
    v = np.asarray(values, float)
    if v.ndim != 2 or v.shape[0] < 2:
        raise ValueError("Нужен массив (runs>=2, points)")
    x = np.arange(1, v.shape[1]+1) if x is None else np.asarray(x)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    mean, half = v.mean(0), 1.96*v.std(0, ddof=1)/np.sqrt(len(v))
    ax.plot(x, mean, label=title)
    ax.fill_between(x, mean-half, mean+half, alpha=.2)
    ax.set(xlabel="Число наблюдений", ylabel=ylabel)
    ax.legend()
    return ax


def table_index(table):
    """Вернуть callable index(alpha,beta)->float для готового массива индексов.

    table : float (102,102), индексация параметрами Beta; невычисленные
    состояния обозначены NaN и приводят к ValueError. Только целые параметры.
    """
    def lookup(alpha, beta):
        """Прочитать индекс по целым alpha,beta>=1; отвергнуть отсутствующее значение."""
        a, b = int(alpha), int(beta)
        if a != alpha or b != beta or a < 1 or b < 1 or max(a,b) >= len(table):
            raise ValueError("Параметры за пределами таблицы")
        value = float(table[a,b])
        if not np.isfinite(value):
            raise ValueError("Состояние не рассчитано в таблице")
        return value
    return lookup


def bandit_tournament(selector, index_fn, runs=200, horizon=100, gamma=.9, seed=20260916):
    """Вернуть dict алгоритм→метрики, сравнить Gittins/epsilon/Thompson.

    selector(alpha,beta,index_fn,rng)->int — студенческий выбор Гиттинса.
    В каждом запуске p_i~Beta(1,1), i=0,1,2. Ленты наград общие между
    алгоритмами и продвигаются только при выборе ручки. Алгоритмы не видят p.
    discount_return, regret : (runs,horizon), накопленные показатели.
    choices : int (runs,horizon), true_p : (runs,3), только для анализа.
    regret=sum_t(max(p)-p[action_t]), без дисконта; это НЕ случайная разность
    с фактическими наградами оракула. epsilon=0.1 фиксирован.
    """
    out = {name: dict(discount_return=np.zeros((runs,horizon)),
                      regret=np.zeros((runs,horizon)), choices=np.zeros((runs,horizon),int),
                      true_p=np.zeros((runs,3))) for name in ("Gittins","epsilon","Thompson")}
    for run in range(runs):
        rng = np.random.default_rng(seed+run)
        probs = rng.beta(1, 1, 3)
        tape = rng.random((3,horizon)) < probs[:,None]
        for alg_index, (name, data) in enumerate(out.items()):
            action_rng = np.random.default_rng(seed+100000+1000*run+alg_index)
            alpha, beta, counts = np.ones(3,int), np.ones(3,int), np.zeros(3,int)
            rewards, regrets = [], []
            for t in range(horizon):
                if name == "Gittins":
                    a = selector(alpha.copy(), beta.copy(), index_fn, action_rng)
                elif name == "Thompson":
                    a = int(np.argmax(action_rng.beta(alpha,beta)))
                else:
                    means = alpha/(alpha+beta)
                    a = int(action_rng.integers(3) if action_rng.random()<.1
                            else action_rng.choice(np.flatnonzero(means==means.max())))
                r = int(tape[a,counts[a]])
                counts[a] += 1
                alpha[a] += r
                beta[a] += 1-r
                rewards.append(gamma**t*r)
                regrets.append(probs.max()-probs[a])
                data["choices"][run,t] = a
            data["discount_return"][run] = np.cumsum(rewards)
            data["regret"][run] = np.cumsum(regrets)
            data["true_p"][run] = probs
    return out


def value_experiment(mc_fn, td_fn, exact_fn, runs=20, steps=10000, length=5,
                     p=.5, gamma=.9, seed=100, td_schedule="constant"):
    """Вернуть dict с точным V, ошибками и последними оценками MC/TD.

    Обновления имеют контракты из notebook. Для каждого seed оба метода видят
    одни и те же переходы фиксированной стратегии. MC обновляется только при
    завершении; неполный последний эпизод не дополняется искусственными наградами.
    rmse_mc,rmse_td : (runs,steps), ошибка по нетерминальным состояниям.
    last_mc,last_td : (runs,length+1); exact : (length+1,).
    mc_counts,td_visits : int (runs,length+1), терминальный столбец нулевой.
    mc_counts — использованные первые посещения в завершённых эпизодах;
    td_visits — все переходы из состояния, включая неполный эпизод.
    td_schedule='constant': eta=.1, 'visits': eta=1/N(s)**0.6.
    """
    exact = exact_fn(length,p,gamma)
    out = dict(exact=exact, rmse_mc=np.zeros((runs,steps)), rmse_td=np.zeros((runs,steps)),
               last_mc=np.zeros((runs,length+1)), last_td=np.zeros((runs,length+1)),
               mc_counts=np.zeros((runs,length+1),dtype=int),
               td_visits=np.zeros((runs,length+1),dtype=int))
    for run in range(runs):
        rng, env = np.random.default_rng(seed+run), Corridor(length)
        s,_ = env.reset()
        vm, vt, counts, visits = np.zeros(length+1),np.zeros(length+1),np.zeros(length+1,int),np.zeros(length+1,int)
        episode = []
        for t in range(steps):
            a = int(rng.random()<p)
            nxt,r,done,_,_ = env.step(a)
            episode.append((s,r))
            visits[s] += 1
            eta = .1 if td_schedule=="constant" else visits[s]**(-.6)
            td_fn(vt,s,r,nxt,done,eta,gamma)
            if done:
                mc_fn(vm,counts,episode,gamma)
                episode=[]
                s,_=env.reset()
            else:
                s=nxt
            out["rmse_mc"][run,t] = np.sqrt(np.mean((vm[:-1]-exact[:-1])**2))
            out["rmse_td"][run,t] = np.sqrt(np.mean((vt[:-1]-exact[:-1])**2))
        out["last_mc"][run],out["last_td"][run]=vm,vt
        out["mc_counts"][run],out["td_visits"][run]=counts,visits
    return out


def train_cliff(action_fn, update_fn, method="sarsa", seed=0, steps=30000,
                epsilon=.1, gamma=.99, step_size=.1):
    """Вернуть dict Q:(48,4), visits:(48,4), falls:(steps,), reward:(steps,).

    Готовый цикл сохраняет next_a для SARSA и использует его на следующем
    переходе. Бюджет — переходы, не эпизоды. Ограничение бюджета не терминал.
    action_fn и update_fn имеют контракты из notebook.
    """
    env,rng = Cliff(),np.random.default_rng(seed)
    Q,visits=np.zeros((48,4)),np.zeros((48,4),int)
    s,_=env.reset()
    a=action_fn(Q,s,epsilon,rng)
    reward,falls=np.zeros(steps),np.zeros(steps)
    for t in range(steps):
        nxt,r,done,_,info=env.step(a)
        na=0 if done else action_fn(Q,nxt,epsilon,rng)
        update_fn(Q,s,a,r,nxt,na,done,method,step_size,gamma)
        visits[s,a]+=1
        reward[t],falls[t]=r,info["fell"]
        if done:
            s,_=env.reset()
            a=action_fn(Q,s,epsilon,rng)
        else:
            s,a=nxt,na
    return dict(Q=Q,visits=visits,reward=reward,falls=falls)


def evaluate_cliff(Q, action_fn, epsilon=0., episodes=100, seed=10000, cap=500, gamma=.99):
    """Вернуть dict скалярных float-метрик; Q при проверке не обновляется.

    success_rate — доля достигших цели; mean_falls — среднее число падений;
    mean_return — средняя обычная сумма наград; mean_discounted_return —
    средняя сумма gamma**t*r_t с первого t=0. gamma: [0,1], по умолчанию .99.
    Все эпизоды входят в средние, включая оборванные на cap; учитываются
    только реально полученные до остановки награды.

    epsilon=0 — жадная оценка; epsilon>0 — поведение с исследованием.
    Лимит cap предотвращает бесконечный цикл; успех требует реального достижения цели.
    """
    env,rng=Cliff(),np.random.default_rng(seed)
    returns,falls,success,discounted_returns=[],[],[],[]
    for _ in range(episodes):
        s,_=env.reset()
        total,nfalls,done=0.,0,False
        discounted=0.
        for t in range(cap):
            a=action_fn(Q,s,epsilon,rng)
            s,r,done,_,info=env.step(a)
            total+=r
            discounted+=gamma**t*r
            nfalls+=info["fell"]
            if done: break
        returns.append(total); falls.append(nfalls); success.append(done)
        discounted_returns.append(discounted)
    return dict(success_rate=float(np.mean(success)),mean_return=float(np.mean(returns)),
                mean_falls=float(np.mean(falls)),
                mean_discounted_return=float(np.mean(discounted_returns)))


def plot_cliff(Q, visits=None):
    """Построить карту жадной стратегии и, если задано, посещений; вернуть Figure.

    Q,visits : (48,4). При равенстве Q показывается первое действие;
    это только условность рисунка, action_fn разрешает ничьи случайно.
    """
    fig,axes=plt.subplots(1,2 if visits is not None else 1,figsize=(12,3),squeeze=False)
    ax=axes[0,0]
    ax.imshow(Q.max(1).reshape(4,12),cmap="viridis")
    for s in range(48):
        r,c=divmod(s,12)
        label="×" if 37<=s<=46 else ("G" if s==47 else ["↑","→","↓","←"][Q[s].argmax()])
        ax.text(c,r,label,ha="center",va="center",color="white")
    ax.set(title="Жадная стратегия",xlabel="Столбец",ylabel="Строка")
    if visits is not None:
        im=axes[0,1].imshow(visits.sum(1).reshape(4,12))
        axes[0,1].set(title="Число посещений",xlabel="Столбец",ylabel="Строка")
        fig.colorbar(im,ax=axes[0,1])
    return fig
