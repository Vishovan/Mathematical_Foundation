"""Необязательные опыты: разреженный субградиент и описанный эллипс."""
import numpy as np
from .sparse import MaxTree
from .conic import polygon,vertices,solve_checked


def run_max_subgradient(component_fn, *, n=256, steps=10000, seed=0):
    """Минимизировать ||x-z||∞ разреженными шагами и запомнить номер рекорда.

    component_fn(value:float)->float задаёт субградиент |value|. n:int>=1,
    steps:int>=0, seed:int>=0; z~Uniform[-.05,.05], x0=0; шаг .2/sqrt(k+1).
    Координата — первый максимум |x-z|; выбор через MaxTree. История полных
    векторов не сохраняется. Возврат dict: x:float(n,) — последняя точка;
    values:float(steps+1,) — значения; best_iteration:int — первый рекорд,
    включая начальную точку; best_value:float; n,steps,seed:int.
    При воспроизведении с теми же n,seed и меньшим steps получается тот же
    префикс. Генератор используется только для создания z; аргументы не меняются.
    """
    if n<1 or steps<0 or seed<0:
        raise ValueError('Нужны n>=1, steps>=0, seed>=0')
    z=np.random.default_rng(seed).uniform(-.05,.05,n)
    x=np.zeros(n);r=-z.copy();tree=MaxTree(abs(r))
    values=[tree.maximum()[1]];best_iteration=0;best_value=values[0]
    for k in range(steps):
        i,_=tree.maximum()
        delta=-.2/np.sqrt(k+1)*float(component_fn(float(r[i])))
        x[i]+=delta;r[i]+=delta;tree.update(i,abs(r[i]))
        value=tree.maximum()[1];values.append(value)
        if value<best_value:
            best_value,best_iteration=value,k+1
    return dict(x=x,values=np.asarray(values),best_iteration=best_iteration,
                best_value=best_value,n=n,steps=steps,seed=seed)


def replay_best(component_fn, result):
    """Вернуть float(n,) лучшей точки повтором до result['best_iteration'].

    component_fn — тот же callback; result — run_max_subgradient. Входы не
    меняются. Повтор использует те же n и seed и требует не более исходных
    steps шагов; на каждом рекорде вектор не копируется.
    """
    return run_max_subgradient(component_fn,n=result['n'],seed=result['seed'],
                               steps=result['best_iteration'])['x']


def enclosing_suite(builder):
    """Решить необязательные задачи описанного эллипса при h=1,2,3.

    builder(points:float(k,2))->(problem,variables); variables: shape:(2,2),
    linear:(2,), offset:скаляр, area_scale:скаляр — CVXPY выражения.
    Возврат list[dict]: h,model — solve_checked; center:float(2,),
    area:float=pi/sqrt(det D),max_vertex_quadratic:float — max квадратичной
    формы по вершинам, должен быть <=1+допуск. При неуспехе значения NaN.
    E={(x-D^-1 d)^T D (x-D^-1 d)<=1}; объём зависит от det D в степени -1/2.
    """
    rows=[]
    for h in (1.,2.,3.):
        A,b=polygon(h);points=vertices(A,b)
        result=solve_checked(*builder(points))
        row=dict(h=h,model=result,center=np.full(2,np.nan),area=np.nan,max_vertex_quadratic=np.nan)
        if result['accepted']:
            D,d=result['values']['shape'],result['values']['linear']
            c=np.linalg.solve(D,d);delta=points-c
            row.update(center=c,area=float(np.pi/np.sqrt(np.linalg.det(D))),
                       max_vertex_quadratic=float(np.max(np.einsum('ij,jk,ik->i',delta,D,delta))))
        rows.append(row)
        print('Описанный эллипс:',h,result['status'],row['area'],row['max_vertex_quadratic'])
    return rows
