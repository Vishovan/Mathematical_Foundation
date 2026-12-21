"""Геометрия, вызовы решателя и воспроизводимые опыты с измерениями."""
from time import perf_counter
from itertools import combinations
import numpy as np
import cvxpy as cp


def polygon(h=2.):
    """Вернуть (A:float(5,2),b:float(5,)) для |x1|<=2,|x2|<=1,x1+x2<=h.

    h:float>0 сохраняет непустую внутренность. Возвращаются новые массивы.
    """
    if not np.isfinite(h) or h <= 0:
        raise ValueError('Нужно h>0')
    return np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.],[1.,1.]]), np.array([2.,2.,1.,1.,h])


def vertices(A, b):
    """Вернуть float(k,2) вершин ограниченного двумерного политопа Ax<=b.

    A:float(m,2), b:float(m,), m>=3; точки упорядочены против часовой стрелки.
    Перебираются пересечения пар прямых; повторы с расстоянием <1e-8 удаляются.
    ValueError при отсутствии минимум трёх вершин. Аргументы не изменяются.
    """
    A,b = np.asarray(A,dtype=float),np.asarray(b,dtype=float)
    if A.ndim!=2 or A.shape[1]!=2 or b.shape!=(len(A),) or not np.isfinite(A).all() or not np.isfinite(b).all():
        raise ValueError('Нужны конечные A:(m,2), b:(m,)')
    points=[]
    for i,j in combinations(range(len(A)),2):
        block=A[[i,j]]
        if abs(np.linalg.det(block))<1e-12:
            continue
        point=np.linalg.solve(block,b[[i,j]])
        if np.max(A@point-b)<=1e-8 and not any(np.linalg.norm(point-p)<1e-8 for p in points):
            points.append(point)
    if len(points)<3:
        raise ValueError('Не найден ограниченный двумерный многоугольник')
    points=np.asarray(points)
    delta=points-points.mean(axis=0)
    return points[np.argsort(np.arctan2(delta[:,1],delta[:,0]))]


def solve_checked(problem, variables):
    """Решить cp.Problem через Clarabel; variables:dict имя→Variable/Expression.

    Возврат dict: status:str; accepted:bool — только optimal и нарушение<=1e-6;
    objective:float (NaN при отсутствии); violation:float максимального нарушения;
    seconds:float время канонизации и решения; values:dict имя→копия ndarray
    или None; error:str либо None. optimal_inaccurate сохраняется и не принимается
    автоматически. SolverError записывается как solver_error, а не успех.
    Матрицы должны задаваться симметричными, PSD-ограничение — через >>, не >=.
    Меняются значения переменных и состояние problem; исходные данные не меняются.
    """
    started=perf_counter()
    error=None
    try:
        problem.solve(solver=cp.CLARABEL,tol_gap_abs=1e-8,tol_gap_rel=1e-8,tol_feas=1e-8,max_iter=300)
        status=problem.status
    except cp.error.SolverError as exc:
        status,error='solver_error',str(exc)
    elapsed=perf_counter()-started
    vals={k:None if v.value is None else np.asarray(v.value).copy() for k,v in variables.items()}
    violation=np.inf
    if status in ('optimal','optimal_inaccurate'):
        violation=max([float(np.max(np.abs(c.violation()))) for c in problem.constraints]+[0.])
    return dict(status=status,accepted=bool(status=='optimal' and violation<=1e-6),
                objective=float(problem.value) if problem.value is not None else np.nan,
                violation=violation,seconds=elapsed,values=vals,error=error)


def largest_circle(A,b):
    """Вернуть результат solve_checked для максимального вписанного круга.

    A:(m,2),b:(m,); переменные values: center:(2,), radius:скаляр>=0.
    Это базовая геометрическая модель; входы не изменяются.
    """
    center=cp.Variable(2)
    radius=cp.Variable(nonneg=True)
    constraints=[A@center+np.linalg.norm(A,axis=1)*radius<=b]
    return solve_checked(cp.Problem(cp.Maximize(radius),constraints),dict(center=center,radius=radius))


def ellipse_suite(builder):
    """Применить builder(A,b)->(problem,variables) при h=1,2,3.

    variables содержит center:(2,), factor:(2,2), area_scale:скаляр — CVXPY
    выражения. Возврат list[dict]: h,A,b,vertices:(k,2),model,circle — результаты
    solve_checked; area:float=pi*det(factor), axes:float(2,) — полуоси по убыванию;
    containment:float — max_i(a_i^Tc+||B^Ta_i||-b_i). При неуспехе численные
    характеристики NaN и ошибка сохраняется. Данные не изменяются.
    """
    rows=[]
    for h in (1.,2.,3.):
        A,b=polygon(h)
        model=solve_checked(*builder(A.copy(),b.copy()))
        row=dict(h=h,A=A,b=b,vertices=vertices(A,b),model=model,circle=largest_circle(A,b),
                 area=np.nan,axes=np.full(2,np.nan),containment=np.nan)
        if model['accepted']:
            B,c=model['values']['factor'],model['values']['center']
            row.update(area=float(np.pi*np.linalg.det(B)),axes=np.linalg.svd(B,compute_uv=False),
                       containment=float(np.max(A@c+np.linalg.norm(A@B,axis=1)-b)))
        rows.append(row)
        print('h=',h,'статус=',model['status'],'площадь=',row['area'],
              'нарушение=',row['containment'],flush=True)
    return rows


def allocate(weights, observations):
    """Вернуть int(m,) чисел наблюдений методом наибольших остатков.

    weights:float(m,), сумма≈1, допустимы погрешности до -1e-7, которые
    обнуляются перед нормировкой; observations:int>=2. Сумма результата точно N.
    При равных остатках предпочтителен меньший индекс. Значительно отрицательные,
    неконечные или нулевые веса вызывают ValueError. Входы не изменяются.
    """
    weights=np.asarray(weights,dtype=float)
    if weights.ndim!=1 or not len(weights) or not np.isfinite(weights).all() or weights.min() < -1e-7 or observations<2:
        raise ValueError('Проверьте веса и число наблюдений')
    weights=np.maximum(weights,0)
    if weights.sum()<=0:
        raise ValueError('Нулевая сумма весов')
    desired=observations*weights/weights.sum()
    counts=np.floor(desired).astype(int)
    remainder=observations-int(counts.sum())
    order=np.lexsort((np.arange(len(weights)),-(desired-counts)))
    counts[order[:remainder]]+=1
    return counts


def measurement_experiment(features, counts, *, repetitions=1000, sigma=1., theta=(1.,-.5)):
    """Сравнить теоретическую и эмпирическую ковариацию МНК.

    features:float(m,2), строки (1,x); counts:int(m,)>=0, сумма N>=2;
    repetitions:int>=2, seed=0…repetitions-1; sigma:float>0; theta:float(2,).
    Для каждого seed создаётся новый независимый шум N(0,sigma^2 I).
    Между дизайнами при одинаковом N переиспользуются номера seed и векторы шума;
    оценки разных дизайнов поэтому не являются независимыми наблюдениями.

    Возврат dict: identifiable:bool; N:int; counts:int(m,); M:float(2,2) — информация за наблюдение; eigenvalues:float(2,);
    covariance,empirical_covariance:float(2,2); errors:float(R,2), строки — seed;
    mse,mse_sem,predicted_mse,worst_variance,empirical_worst_variance:float.
    Для сингулярного плана covariance и скаляры NaN, errors:(0,2), identifiable=False;
    псевдообратная не используется для сокрытия неидентифицируемости.
    При корректном плане оценка вычисляется np.linalg.lstsq. Входы не изменяются.
    """
    features=np.asarray(features,dtype=float)
    counts=np.asarray(counts)
    if features.ndim!=2 or features.shape[1]!=2 or counts.shape!=(len(features),) or not np.issubdtype(counts.dtype,np.integer) or np.any(counts<0) or counts.sum()<2:
        raise ValueError('Неверные формы features/counts или бюджет')
    if repetitions<2 or sigma<=0 or not np.isfinite(features).all() or not np.isfinite(sigma):
        raise ValueError('Нужны конечные данные, sigma>0, repetitions>=2')
    X=np.repeat(features,counts,axis=0)
    N=len(X)
    M=X.T@X/N
    eigenvalues=np.linalg.eigvalsh(M)
    out=dict(N=N,counts=counts.copy(),M=M,eigenvalues=eigenvalues,
             identifiable=bool(np.linalg.matrix_rank(X)==2),errors=np.empty((0,2)),
             covariance=np.full((2,2),np.nan),empirical_covariance=np.full((2,2),np.nan),
             mse=np.nan,mse_sem=np.nan,predicted_mse=np.nan,worst_variance=np.nan,
             empirical_worst_variance=np.nan)
    if not out['identifiable']:
        return out
    noise=np.column_stack([np.random.default_rng(s).normal(0,sigma,N) for s in range(repetitions)])
    Y=(X@np.asarray(theta,dtype=float))[:,None]+noise
    errors=np.linalg.lstsq(X,Y,rcond=None)[0].T-np.asarray(theta)
    covariance=sigma**2/N*np.linalg.inv(M)
    vals,vecs=np.linalg.eigh(covariance)
    squared=np.sum(errors**2,axis=1)
    out.update(errors=errors,covariance=covariance,empirical_covariance=np.cov(errors,rowvar=False),
               mse=float(squared.mean()),mse_sem=float(squared.std(ddof=1)/np.sqrt(repetitions)),
               predicted_mse=float(np.trace(covariance)),worst_variance=float(vals[-1]),
               empirical_worst_variance=float(np.var(errors@vecs[:,-1],ddof=1)))
    return out


def design_suite(builder, information_fn):
    """Вернуть (designs,experiments) для uniform,D,A,E и N=200,40.

    builder(features,criterion)->(cp.Problem,variables), criterion:'D'/'A'/'E';
    variables: weights:(m,), information:(2,2), criterion_value:скаляр выражения.
    information_fn(features,weights)->float(2,2), без изменений аргументов.
    features=(1,x), x=0,.25,…,2. designs:dict имя→dict model,weights,M,
    determinant,trace_inverse,min_eigenvalue; model=None для uniform.
    experiments:dict N→dict имя→measurement_experiment, 1000 seed, sigma=1.
    При неуспешном решении дизайн сохраняется со статусом, в experiments
    ставится None. Такие случаи нужно сообщать, а не удалять из таблицы.
    """
    xs=np.linspace(0,2,9)
    features=np.column_stack([np.ones(9),xs])
    designs={}
    for criterion in ('uniform','D','A','E'):
        model=None if criterion=='uniform' else solve_checked(*builder(features.copy(),criterion))
        weights=np.ones(9)/9 if model is None else model['values'].get('weights')
        row=dict(model=model,weights=weights,M=None,determinant=np.nan,
                 trace_inverse=np.nan,min_eigenvalue=np.nan)
        if model is None or model['accepted']:
            weights=np.maximum(weights,0);weights/=weights.sum()
            M=np.asarray(information_fn(features,weights))
            row.update(weights=weights,M=M,determinant=float(np.linalg.det(M)),
                       trace_inverse=float(np.trace(np.linalg.inv(M))),
                       min_eigenvalue=float(np.linalg.eigvalsh(M)[0]))
        designs[criterion]=row
        print('Дизайн',criterion,'веса=',row['weights'],
              'статус=', 'задан' if model is None else model['status'],flush=True)
    experiments={}
    for N in (200,40):
        experiments[N]={}
        for name,row in designs.items():
            if row['M'] is None:
                experiments[N][name]=None
                continue
            ev=measurement_experiment(features,allocate(row['weights'],N))
            experiments[N][name]=ev
            print('N=',N,name,'MSE=',ev['mse'],'±',1.96*ev['mse_sem'],
                  'прогноз=',ev['predicted_mse'],'числа наблюдений=',ev['counts'],flush=True)
    return designs,experiments
