"""Графики с отдельными панелями для методов и одинаковыми шкалами."""
import numpy as np
import matplotlib.pyplot as plt


METHODS={'gd':'Полный GD','uniform':'Равномерный CD','weighted':'CD: p ∝ Lᵢ','greedy':'Жадный CD (дерево)','scan':'Жадный CD (просмотр)'}


def plot_sparse(suite, horizontal='work'):
    """Вернуть список двух Figure, по режиму весов, 2×2 панели методов.

    suite: результат sparse_suite; horizontal:'work'/'iterations'/'seconds'.
    Показаны среднее F-F* и ±1.96 SEM по независимым seed для случайных методов.
    Для детерминированных методов полосы нет. Значения <=1e-14*F(x0) обрезаются
    только при отображении на логарифмической оси. Для времени seed выровнены
    по общим точкам работы: абсцисса — среднее накопленное время.
    Аргументы не изменяются; Figure не сохраняются на диск.
    """
    labels={'work':'Обновлённые координаты','iterations':'Итерации метода','seconds':'Время оптимизации, с'}
    if horizontal not in labels:
        raise ValueError('Неизвестная горизонтальная ось')
    figs=[]
    for regime,methods in suite.items():
        fig,axes=plt.subplots(2,2,figsize=(12,8),sharey=True,layout='constrained')
        for ax,(method,runs) in zip(axes.flat,methods.items()):
            y=np.array([r['gap'] for r in runs])
            x=np.mean([r[horizontal] for r in runs],axis=0)
            floor=max(float(y[0,0])*1e-14,1e-18)
            mean=y.mean(axis=0)
            ax.semilogy(x,np.maximum(mean,floor),marker='.',label='Среднее' if len(runs)>1 else 'Один запуск')
            if len(runs)>1:
                half=1.96*y.std(axis=0,ddof=1)/np.sqrt(len(runs))
                ax.fill_between(x,np.maximum(mean-half,floor),np.maximum(mean+half,floor),alpha=.2,label='±1.96 SEM по 10 seed')
            ax.set(title=METHODS[method],xlabel=labels[horizontal],ylabel='F(x)−F*')
            ax.grid(True);ax.legend(fontsize=8)
        fig.suptitle('Единичные веса' if regime=='uniform_weights' else 'Неоднородные веса: 1 и 1000')
        figs.append(fig)
    return figs


def plot_scaling(rows):
    """Вернуть Figure с задержкой, подготовкой и памятью; rows из scaling_suite.

    Отдельная линия на метод; n — размерность. Задержки GD и CD относятся
    к разному объёму работы на итерацию. Память — постоянные массивы, не пик RSS.
    """
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for method in ('gd','uniform','greedy','scan'):
        selected=[r for r in rows if r['method']==method]
        x=[r['n'] for r in selected]
        for ax,key,scale in zip(axes,('seconds_per_step','initialization_seconds','array_bytes'),(1,1,1/2**20)):
            ax.loglog(x,[r[key]*scale for r in selected],'o-',label=METHODS[method])
    for ax,title,ylabel in zip(axes,('Задержка одной итерации','Инициализация','Постоянные массивы'),
                               ('Секунды/итерация','Секунды','МиБ')):
        ax.set(xlabel='Размерность n',ylabel=ylabel,title=title);ax.grid(True);ax.legend(fontsize=7)
    return fig


def plot_ellipses(rows):
    """Вернуть Figure с тремя политопами, вписанными эллипсами и кругами.

    rows из ellipse_suite. Цвета различают геометрию, координаты безразмерные.
    Обе оси и масштаб одинаковы во всех панелях. Неуспешное решение помечается.
    """
    fig,axes=plt.subplots(1,3,figsize=(14,5),sharex=True,sharey=True,layout='constrained')
    unit=np.array([np.cos(np.linspace(0,2*np.pi,401)),np.sin(np.linspace(0,2*np.pi,401))])
    for ax,row in zip(axes,rows):
        points=np.vstack([row['vertices'],row['vertices'][0]])
        ax.plot(points[:,0],points[:,1],'k-',label='Граница политопа')
        if row['model']['accepted']:
            value=row['model']['values'];xy=value['center'][:,None]+value['factor']@unit
            ax.plot(*xy,label='Эллипс');ax.scatter(*value['center'],s=20)
        if row['circle']['accepted']:
            value=row['circle']['values'];xy=value['center'][:,None]+float(value['radius'])*unit
            ax.plot(*xy,'--',label='Максимальный круг')
        ax.set(title=f"h={row['h']:g}; площадь={row['area']:.4f}\n{row['model']['status']}",xlabel='x₁',ylabel='x₂',aspect='equal',xlim=(-2.3,2.3),ylim=(-1.3,1.3))
        ax.grid(True);ax.legend(fontsize=7)
    return fig


def plot_allocations(designs):
    """Вернуть Figure 2×2: непрерывные веса девяти входов для каждого дизайна.

    designs из design_suite; столбцы — частоты λ, не целочисленные количества.
    Непринятый решателем дизайн помечается текстом.
    """
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True,layout='constrained')
    for ax,(name,row) in zip(axes.flat,designs.items()):
        if row['M'] is None:
            ax.text(.5,.5,'Решение не принято',transform=ax.transAxes,ha='center')
        else:
            ax.bar(np.linspace(0,2,9),row['weights'],width=.16)
        ax.set(title=name,xlabel='Вход x',ylabel='Доля наблюдений λ');ax.set_ylim(0,1);ax.grid(True)
    return fig


def plot_uncertainty(experiments, observations=200):
    """Вернуть Figure 2×2: ошибки первых 100 seed и контур δᵀCov⁻¹δ=1.

    experiments из design_suite; observations:int 40 или 200. Контур соответствует
    единичному квадратичному уровню и НЕ называется 95%-й областью. Теоретическая
    ковариация рассчитана для реализованного целочисленного плана.
    """
    fig,axes=plt.subplots(2,2,figsize=(10,8),sharex=True,sharey=True,layout='constrained')
    angle=np.linspace(0,2*np.pi,300);unit=np.array([np.cos(angle),np.sin(angle)])
    for ax,(name,ev) in zip(axes.flat,experiments[observations].items()):
        if ev is None or not ev['identifiable']:
            ax.text(.5,.5,'Нет идентифицируемого решения',transform=ax.transAxes,ha='center')
        else:
            errors=ev['errors'][:100]
            ax.scatter(errors[:,0],errors[:,1],s=10,alpha=.35,label='Ошибки: seed 0–99')
            vals,vecs=np.linalg.eigh(ev['covariance'])
            xy=(vecs@np.diag(np.sqrt(vals)))@unit
            ax.plot(*xy,color='tab:red',label='Единичный контур Cov')
        ax.set(title=name,xlabel='Ошибка θ₀',ylabel='Ошибка θ₁',aspect='equal');ax.grid(True);ax.legend(fontsize=7)
    fig.suptitle(f'N={observations}, σ=1; общие шкалы; контур не является 95%-й областью')
    return fig


def plot_mse(experiments):
    """Вернуть Figure: MSE ±1.96 SEM по 1000 наборам и аналитический прогноз.

    experiments из design_suite. По одной панели на дизайн, горизонталь — N.
    Ошибка среднего относится к MSE, не к каждой оценке θ; входы не изменяются.
    """
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True,layout='constrained')
    budgets=sorted(experiments)
    for ax,name in zip(axes.flat,('uniform','D','A','E')):
        rows=[experiments[N].get(name) for N in budgets]
        if all(r is not None and r['identifiable'] for r in rows):
            ax.errorbar(budgets,[r['mse'] for r in rows],yerr=[1.96*r['mse_sem'] for r in rows],fmt='o-',capsize=4,label='MSE ±1.96 SEM')
            ax.plot(budgets,[r['predicted_mse'] for r in rows],'s--',label='tr Cov')
        ax.set(title=name,xlabel='Число наблюдений N',ylabel='Средняя ||θ̂−θ||²',xticks=budgets);ax.grid(True);ax.legend(fontsize=8)
    return fig
