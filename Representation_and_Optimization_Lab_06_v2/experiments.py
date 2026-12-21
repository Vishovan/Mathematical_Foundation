"""Данные, эксперименты и графики лабораторной 6."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

K = [1, 2, 4, 8, 16, 32, 64]
POINTS = np.array([[3., 1.], [-1., 1.], [1., 2.], [1., 0.]])


def digits():
    """Вернуть train (1600,64), test (400,64) и индекс фиксированной тестовой восьмёрки. Яркости от 0 до 1."""
    with np.load(Path(__file__).with_name('digits8.npz')) as data:
        x = data['images'].reshape(-1, 64) / 255
        order = np.random.default_rng(6).permutation(len(x))
        idx = np.flatnonzero(data['labels'][order[1600:]] == 8)[0]
    return x[order[:1600]], x[order[1600:]], idx


def preview_digit():
    """Показать исходную восьмёрку в координатах пикселей."""
    _, test, i = digits()
    plt.imshow(test[i].reshape(8, 8), cmap='gray', vmin=0, vmax=1)
    plt.xlabel('Столбец'); plt.ylabel('Строка'); plt.title('Выбранная восьмёрка'); plt.show()


def pca_experiment(fit, encode, decode):
    """Проверить три функции из задания 1 на четырёх точках и локальных цифрах. Показать проекции, ошибки и галерею."""
    mean, basis, _ = fit(POINTS)
    projected = decode(encode(POINTS, mean, basis[:1]), mean, basis[:1])
    for point, foot in zip(POINTS, projected):
        plt.plot(*np.stack([point, foot]).T, 'o:', color='tab:blue')
    ends = mean + np.array([[-2.5], [2.5]]) * basis[0]
    plt.plot(*ends.T, label='Главная ось'); plt.axis('equal'); plt.xlabel('x'); plt.ylabel('y'); plt.legend(); plt.show()
    train, test, i = digits()
    mean, basis, spectrum = fit(train)
    fig, axes = plt.subplots(len(K), 3, figsize=(6, 12), constrained_layout=True)
    errors = []
    for k, row in zip(K, axes):
        recon = [decode(encode(x, mean, basis[:k]), mean, basis[:k]) for x in (train, test)]
        errors.append([np.mean((a-b)**2) for a,b in zip((train,test),recon)] + [sum(spectrum[k:])/64])
        for ax, image in zip(row,[test[i],recon[1][i],abs(test[i]-recon[1][i])]):
            ax.imshow(image.reshape(8,8), cmap='gray', vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
        row[0].set_ylabel(f'k={k}')
    for ax,title in zip(axes[0],['Оригинал','Восстановление','Ошибка |Δ|']): ax.set_title(title)
    plt.show()
    errors = np.asarray(errors)
    print("k | MSE train | MSE test | спектр train / 64")
    for k, err in zip(K, errors): print(k, *[f"{v:.6g}" for v in err])
    for col,name,style in zip(errors.T,['Train','Test','Спектр train'],['o-','s-','x--']): plt.plot(K,col,style,label=name)
    plt.xlabel('Размер кода'); plt.ylabel('MSE на пиксель'); plt.legend(); plt.show()
    assert np.allclose(errors[:,0],errors[:,2]) and errors[-1,1]<1e-18


def clouds(seed, per_class):
    """Сгенерировать независимые объекты четырёх классов: признаки (4n,5), метки (4n,). seed — целое, n=per_class>0."""
    rng=np.random.default_rng(seed)
    labels=np.repeat(np.arange(4),per_class)
    centers=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    x=rng.normal(size=(len(labels),5))*[.24,.24,2,.7,.7]
    x[:,:2]+=centers[labels]
    return x,labels


def pairs(labels):
    """По одномерным меткам вернуть индексы всех неупорядоченных пар и булеву метку совпадения."""
    a,b=np.triu_indices(len(labels),1)
    return a,b,labels[a]==labels[b]


def initial(seed):
    return np.random.default_rng(seed).normal(0,.25,(2,5))


def highlights():
    x,y=clouds(13,8); a,b,same=pairs(y)
    dist=np.linalg.norm((x[a]-x[b])@initial(0).T,axis=1)
    return [np.where(same,dist,-np.inf).argmax(),np.where(~same,dist,np.inf).argmin()]


def maps(frames,titles):
    x,y=clouds(13,8); a,b,_=pairs(y)
    coords=[x@w.T for w in frames]
    lim=max(.1,max(abs(z).max() for z in coords))*1.12
    cols=min(3,len(coords)); rows=(len(coords)+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(3.5*cols,3.6*rows),squeeze=False,constrained_layout=True)
    for ax,z,title in zip(axes.flat,coords,titles):
        ax.scatter(*z.T,c=y,cmap='tab10',vmin=0,vmax=9)
        for i,color in zip(highlights(),['blue','red']):
            ax.plot(*z[[a[i],b[i]]].T,color=color,label=f'{a[i]}–{b[i]}')
        ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect='equal',xlabel='Код 1',ylabel='Код 2',title=title); ax.legend()
    plt.show()


def preview_pairs():
    """Показать пары на исходной карте объектов; синий отрезок соединяет похожие объекты."""
    maps([initial(0)],['До обучения'])


def siamese_experiment(embed, loss_grad, threshold, rates):
    """Обучить общий энкодер по функциям задания 2. Вывести снимки и частоты ошибок на независимых объектах."""
    train,y=clouds(11,24); a,b,same=pairs(y)
    val,v=clouds(12,8); test,t=clouds(13,8)
    def distances(x,labels,w):
        left,right,match=pairs(labels); z=embed(x,w)
        return np.linalg.norm(z[left]-z[right],axis=1),match
    snapshots=[]; titles=[]; diagnostics=[]
    for balanced in (False,True):
        results=[]; final_diagnostics=[]
        for seed in range(10):
            w=initial(seed); rng=np.random.default_rng(seed)
            frames=[w.copy()]
            for step in range(1,501):
                pos=rng.choice(np.flatnonzero(same),16)
                other=rng.choice(np.flatnonzero(~same if balanced else same),16)
                ix=np.r_[pos,other]
                _,g=loss_grad(train[a[ix]],train[b[ix]],same[ix],w,2.)
                w=w-.03*g
                if step in (50,500): frames.append(w.copy())
            tau=threshold(*distances(val,v,w)); d,match=distances(test,t,w)
            results.append(rates(d,match,tau))
            def metrics(weights):
                return (np.linalg.norm(weights), np.var(embed(train,weights),axis=0).sum(),
                        threshold(*distances(val,v,weights)))
            final_diagnostics.append(metrics(w))
            if seed==0:
                mode='Баланс' if balanced else 'Только похожие'
                snapshots.extend(frames); titles.extend([f'{mode}, t={j}' for j in (0,50,500)])
                diagnostic=np.array([metrics(weights) for weights in frames])
                diagnostics.append((mode,diagnostic))
                print(f'{mode}, seed=0: шаг | ||W||_F | trace Cov train | tau validation | расстояния двух отмеченных test-пар | решения')
                for t_step,weights,values in zip((0,50,500),frames,diagnostic):
                    ds,_=distances(test,t,weights); highlighted=ds[highlights()]
                    print(t_step, *[f'{value:.6g}' for value in values], highlighted,
                          np.where(highlighted<=values[2], 'похожи', 'непохожи'))
                for mask,label in [(match,'Похожие'),(~match,'Непохожие')]:
                    plt.hist(d[mask],bins=np.linspace(0,max(d.max(),tau,0.001)+.01,26),density=True,alpha=.45,label=label)
                plt.axvline(tau,color='black',label='Порог validation')
                for i,color in zip(highlights(),['blue','red']): plt.axvline(d[i],color=color,ls=':',label=f'Пара {pairs(t)[0][i]}–{pairs(t)[1][i]}')
                plt.xlabel('Расстояние'); plt.ylabel('Плотность'); plt.title(mode); plt.legend(); plt.show()
        print('Баланс' if balanced else 'Только похожие','— ложные совпадения и различия, среднее ± SEM:',np.mean(results,0),np.std(results,0,ddof=1)/np.sqrt(10))
        print('Финальные ||W||_F, trace Cov train, tau validation — среднее по 10 seed:',np.mean(final_diagnostics,axis=0))
    maps(snapshots,titles)
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),constrained_layout=True)
    for mode,values in diagnostics:
        for ax,column in zip(axes,values.T): ax.plot([0,50,500],column,'o-',label=mode)
    for ax,label in zip(axes,['Норма W (Фробениус)','След ковариации кодов train','Порог на validation']):
        ax.set(xlabel='Шаг SGD',ylabel=label,title='seed=0');ax.legend(fontsize=8)
    plt.show()


def functions(kind):
    if kind=='корень':
        return (lambda x:np.hypot(1,x),lambda x:x/np.hypot(1,x),lambda x:np.hypot(1,x)**-3)
    return (lambda x:np.cos(x)+x*x/10,lambda x:-np.sin(x)+x/5,lambda x:-np.cos(x)+.2)


def preview_models():
    """Показать поверхность первого опыта и три стартовых положения."""
    f,_,_=functions('корень'); x=np.linspace(-2,2,400)
    plt.plot(x,f(x)); starts=np.array([.9,1,1.1]); plt.scatter(starts,f(starts),color='red')
    plt.xlabel('x'); plt.ylabel('f(x)'); plt.title('Три старта на одной функции'); plt.show()


def newton_experiment(newton,cubic):
    """Сравнить шаги по контрактам задания 3; вывести траектории, модели и изменения значений."""
    for kind,starts in [('корень',[.9,1.,1.1]),('косинус',[.8])]:
        f,grad,hess=functions(kind)
        fig,(ax,path,objective)=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
        xx=np.linspace(-2,3,501); ax.plot(xx,f(xx),'k',label='Функция')
        for start in starts:
            g,H=grad(start),hess(start); h=xx-start
            for name,fn,M in [('Ньютон',newton,0),('Кубический',cubic,1)]:
                step=lambda x: fn(grad(x),hess(x),1.) if M else fn(grad(x),hess(x))
                s=step(start); q=lambda u:f(start)+g*u+H*u*u/2+M*abs(u)**3/6
                if start==starts[0]:
                    ax.plot(xx,q(h),'--',label=name); ax.scatter(start+s,f(start+s))
                print(kind,start,name,'шаг / прогноз / факт',s,q(s)-f(start),f(start+s)-f(start))
                x=start; trajectory=[x]; values=[f(x)]; status='лимит 25'
                for _ in range(25):
                    try:
                        nxt=x+step(x)
                    except (ValueError, FloatingPointError, OverflowError):
                        status='невозможно вычислить шаг'; break
                    if not np.isfinite(nxt): status='неконечная итерация'; break
                    x=nxt; trajectory.append(x); values.append(f(x))
                    if abs(x)>1e5: status='выход за предел |x|'; break
                    if abs(grad(x))<1e-9:
                        status='малая норма градиента'; break
                path.plot(range(len(trajectory)),trajectory,label=f'{name}, {start}')
                objective.plot(range(len(values)),values,label=f'{name}, {start}')
                print(f'  {status}; x={x:.7g}; f={f(x):.7g}; |f′|={abs(grad(x)):.7g}; f″={hess(x):.7g}')
        ax.set(xlabel='x',ylabel='Значение',title=f'Модели из x={starts[0]}');ax.legend()
        path.set(xlabel='Номер шага',ylabel='x (со знаком)',yscale='symlog',title='Траектории');path.legend(fontsize=8)
        objective.set(xlabel='Номер шага',ylabel='f(x)',yscale='symlog',title='Истинная функция');objective.legend(fontsize=8)
        plt.show()


def tensor_experiment(contract,model,hessian):
    """Построить карты на сетке 121×121 и срез через ручную точку; M — коэффициент регуляризации."""
    x=np.array([-1.,-1.]); grid=np.linspace(-3,3,121); X,Y=np.meshgrid(grid,grid)
    points=np.stack([X,Y],axis=-1); truth=np.sum((x+points)**4,axis=-1)/24
    anchor=np.array([1.5,1.5]); v=np.array([1.,-1.])/np.sqrt(2); ts=np.linspace(-1,1,101)
    fig,axes=plt.subplots(5,3,figsize=(12,17),constrained_layout=True)
    for M,row in zip([0,.75,1,1.5,3],axes):
        gap=model(x,points,M,contract)-truth
        eig=np.linalg.eigvalsh(hessian(x,points,M))[...,0]
        for ax,z,title in zip(row,[gap,eig],['Ошибка модели','Минимальная кривизна']):
            from matplotlib.colors import SymLogNorm
            norm=SymLogNorm(linthresh=.01,vmin=-max(abs(z).max(),.01),vmax=max(abs(z).max(),.01))
            im=ax.pcolormesh(X,Y,z,cmap='RdBu',norm=norm,shading='auto'); fig.colorbar(im,ax=ax)
            ax.plot(*anchor,'k*');ax.set(aspect='equal',xlabel='h₁',ylabel='h₂',title=f'{title}, M={M}')
        values=model(x,anchor+ts[:,None]*v,M,contract)
        row[2].plot(ts,values);row[2].set(xlabel='t вдоль v',ylabel='Ω',title=f'Срез через звезду, M={M}')
        ind=np.unravel_index(eig.argmin(),eig.shape);print('M / min(Ω−f) / худшая точка сетки / min eig',M,gap.min(),points[ind],eig[ind])
    plt.show()


def check_pca(fit, encode, decode):
    """Независимые быстрые проверки, не требующие обучения на изображениях."""
    X=np.array([[2.,1.,0.],[-2.,1.,0.],[0.,-2.,1.],[0.,0.,-1.]])
    original=X.copy(); mean,V,spectrum=fit(X)
    assert np.array_equal(X,original), 'fit_pca изменяет вход'
    assert mean.shape==(3,) and V.shape==(3,3) and spectrum.shape==(3,)
    assert np.allclose(mean,X.mean(axis=0)), 'Среднее'
    C=(X-mean).T@(X-mean)/len(X)
    assert np.allclose(V@V.T,np.eye(3)), 'Оси должны быть ортонормированы'
    assert np.allclose(C@V.T,V.T*spectrum), 'Спектр или направления'
    assert np.all(np.diff(spectrum)<=1e-12), 'Порядок спектра'
    z=encode(X,mean,V); assert z.shape==X.shape
    assert np.allclose(decode(z,mean,V),X), 'Восстановление полным базисом'
    z1=encode(X,mean,V[:1]); projected=decode(z1,mean,V[:1])
    assert z1.shape==(4,1) and projected.shape==X.shape
    assert np.allclose((X-projected)@V[:1].T,0), 'Ортогональность остатка'
    assert np.isclose(np.mean((X-projected)**2),spectrum[1:].sum()/3)
    print('PCA: быстрые тесты пройдены')


def check_siamese(embed, loss_grad, rates, threshold):
    A=np.array([[1.,1.],[1.,0.]]); B=np.zeros_like(A)
    W=np.array([[1.,.25]]); same=np.array([False,True]); direction=np.array([[.4,-.3]])
    delta=1e-5; loss,g=loss_grad(A,B,same,W,2.)
    fd=(loss_grad(A,B,same,W+delta*direction,2.)[0]-loss_grad(A,B,same,W-delta*direction,2.)[0])/(2*delta)
    assert g.shape==W.shape and np.isclose(fd,(g*direction).sum()), 'Направленная производная'
    other_loss,other_grad=loss_grad(B,A,same,W,2.)
    assert np.isclose(loss,other_loss) and np.allclose(g,other_grad), 'Перестановка входов'
    assert np.allclose(embed(A,W),A@W.T), 'Форма или значения кодов'
    for w in [np.zeros((1,2)),np.array([[2.,0.]]),np.array([[3.,0.]])]:
        l,gg=loss_grad(A[:1],B[:1],same[:1],w,2.)
        assert np.isfinite(l) and np.allclose(gg,0), 'Границы контрастной потери'
    dist=np.array([.1,.2,.2,.9]); match=np.array([True,False,True,False])
    assert np.allclose(rates(dist,match,.2),[.5,0]), 'FAR/FRR или правило <= tau'
    assert np.isclose(threshold(dist,match),.1), 'Выбор наименьшего из равноценных порогов'
    dist=np.array([.1,.1]); match=np.array([True,False])
    assert threshold(dist,match)==np.nextafter(.1,-np.inf), 'Кандидат отклонить все пары'
    print('Сиамская сеть: быстрые тесты пройдены')


class ValueOracle:
    """Счётчик вызовов функции; при необходимости свежий ограниченный шум."""
    def __init__(self, value, noise_amplitude=0., seed=0):
        self.value=value; self.noise_amplitude=noise_amplitude
        self.rng=np.random.default_rng(seed); self.calls=0
    def __call__(self,W):
        self.calls+=1
        value=float(self.value(W))
        if self.noise_amplitude:
            value+=self.rng.uniform(-self.noise_amplitude,self.noise_amplitude)
        return value


def check_fd(coordinate, two_point):
    W=np.array([[.4,-.3],[.2,.7]]); W0=W.copy()
    G=np.array([[2.,-3.],[.5,1.]]); F=ValueOracle(lambda w: 1.+np.sum(G*w))
    g=coordinate(F,W,1e-4)
    assert g.shape==W.shape and np.allclose(g,G), 'Покоординатная оценка'
    assert F.calls==2*W.size, 'Число вызовов F в покоординатном методе'
    u=np.array([[.5,-.5],[.5,.5]]); u0=u.copy(); F.calls=0
    g=two_point(F,W,1e-4,u)
    assert g.shape==W.shape and np.allclose(g,W.size*np.sum(G*u)*u), 'Двухточечная оценка'
    assert F.calls==2 and np.array_equal(W,W0) and np.array_equal(u,u0), 'Бюджет или изменение аргументов'
    print('Безградиентные оценки: быстрые тесты пройдены')


def contrastive_value(A,B,same,W,margin):
    """Значение F на фиксированном батче, без вычисления градиента."""
    d=np.linalg.norm((A-B)@W.T,axis=1)
    return .5*np.mean(np.where(same,d**2,np.maximum(0,margin-d)**2))


def fd_experiment(loss_grad, coordinate, two_point, noise_amplitude=0.):
    """RMSE оценок на одном фиксированном батче; бюджет на одну оценку."""
    train,labels=clouds(11,24); a,b,same=pairs(labels)
    rng=np.random.default_rng(42)
    ix=np.r_[rng.choice(np.flatnonzero(same),16),rng.choice(np.flatnonzero(~same),16)]
    A,B,match=train[a[ix]],train[b[ix]],same[ix]; W=initial(0); margin=2.
    value=lambda w:contrastive_value(A,B,match,w,margin)
    loss,g=loss_grad(A,B,match,W,margin)
    assert np.isclose(loss,value(W)), 'loss_grad и F должны вычислять одну потерю'
    norm=np.linalg.norm(g); assert norm>0 and np.isfinite(norm)
    repetitions=40; budgets=np.array([1,2,5,10,20,50]); hs=np.logspace(-8,0,9); h0=1e-3
    directions=rng.normal(size=(repetitions,int(budgets.max()),*W.shape))
    directions/=np.linalg.norm(directions,axis=(-2,-1),keepdims=True)
    def oracle(): return ValueOracle(value,noise_amplitude,seed=773)
    def coord_error(h):
        F=oracle(); errors=[]
        for _ in range(repetitions if noise_amplitude else 1):
            before=F.calls; estimate=coordinate(F,W,h)
            assert F.calls-before==2*W.size, 'Неверный бюджет покоординатной оценки'
            errors.append(np.linalg.norm(estimate-g)**2)
        return np.sqrt(np.mean(errors))/norm
    def random_errors(h,b_values):
        F=oracle(); errors=[]; count=max(b_values)
        for us in directions:
            estimates=[]
            for u in us[:count]:
                before=F.calls; estimates.append(two_point(F,W,h,u))
                assert F.calls-before==2, 'Неверный бюджет двухточечной оценки'
            means=np.cumsum(estimates,axis=0)/np.arange(1,count+1)[:,None,None]
            errors.append(np.sum((means[np.asarray(b_values)-1]-g)**2,axis=(1,2)))
        return np.sqrt(np.mean(errors,axis=0))/norm
    coord0=coord_error(h0); random0=random_errors(h0,budgets)
    coord_h=[coord_error(h) for h in hs]; random_h=[random_errors(h,[10])[0] for h in hs]
    print(f'p={W.size}, ||g||_F={norm:.6g}, шум Δ={noise_amplitude:g}, повторов={repetitions}')
    print(f'Покоординатная оценка, {2*W.size} вызовов, h={h0:g}, ошибка={coord0:.6g}')
    print('Двухточечная оценка: b | вызовов | относительная RMSE')
    for b,err in zip(budgets,random0): print(b,2*b,f'{err:.6g}')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    # Нулевые ошибки отображаются на уровне машинной точности только на лог-шкале.
    floor=np.finfo(float).eps
    ax.loglog(2*budgets,np.maximum(random0,floor),'o-',label='Случайные направления')
    ax.loglog([2*W.size],[max(coord0,floor)],'s',label='Покоординатные разности')
    ax.set(xlabel='Вызовы F на оценку',ylabel='Относительная RMSE',title=f'h={h0:g}, Δ={noise_amplitude:g}');ax.legend()
    bx.loglog(hs,np.maximum(coord_h,floor),'s-',label='Покоординатные (20 вызовов)')
    bx.loglog(hs,np.maximum(random_h,floor),'o-',label='Случайные, b=10 (20 вызовов)')
    bx.set(xlabel='Шаг h',ylabel='Относительная RMSE',title=f'Фиксированный бюджет, Δ={noise_amplitude:g}');bx.legend()
    plt.show()
    return dict(budgets=2*budgets,random_rmse=random0,coordinate_error=coord0,hs=hs,coordinate_h=np.array(coord_h),random_h=np.array(random_h))


def check_newton(newton,cubic):
    assert np.isclose(newton(2.,4.),-.5), 'Шаг Ньютона'
    try: newton(1.,0.)
    except ValueError: pass
    else: raise AssertionError('При H=0 ожидается ValueError')
    grid=np.linspace(-10,10,10001)
    for g,H,M in [(1.,2.,3.),(-.5,-2.,2.),(0.,-1.,2.),(0.,1.,2.)]:
        s=cubic(g,H,M); q=lambda u:g*u+H*u*u/2+M*abs(u)**3/6
        assert np.isfinite(s) and np.isclose(g+H*s+M*s*abs(s)/2,0,atol=1e-8), 'Стационарность кубического шага'
        assert q(s)<=min(0,q(grid).min())+1e-8, 'Сравнение значений модели'
        if g==0 and H<0: assert s<0, 'Из равных минимумов нужен меньший шаг'
    print('Ньютон и кубическая регуляризация: быстрые тесты пройдены')


def check_tensor(contract,model,hessian):
    x=np.array([.3,-.7]); hs=np.array([[.2,.4],[-.3,.6],[0.,0.]])
    assert np.asarray(contract(x,hs)).shape==(3,), 'Контракция: пакетная форма'
    assert np.allclose(contract(x,2*hs),8*contract(x,hs)), 'Однородность контракции'
    assert np.asarray(model(x,hs,2.,contract)).shape==(3,), 'Модель: пакетная форма'
    assert np.isclose(model(x,hs[-1],2.,contract),np.sum(x**4)/24), 'Модель в якоре'
    H=hessian(x,hs,2.); assert H.shape==(3,2,2) and np.allclose(H,np.swapaxes(H,-1,-2))
    h=hs[0]; eps=1e-4; f=lambda z:model(x,z,2.,contract)
    for u in [np.array([1.,0.]),np.array([0.,1.]),np.array([1.,-1.])/np.sqrt(2)]:
        fd=(f(h+eps*u)+f(h-eps*u)-2*f(h))/eps**2
        assert np.isclose(fd,u@H[0]@u,rtol=1e-5,atol=1e-7), 'Гессиан по шагу h'
    print('Тензорная модель: быстрые тесты пройдены')
