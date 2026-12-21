"""Готовые воспроизводимые эксперименты; математические ядра передаются извне."""
import numpy as np
import matplotlib.pyplot as plt

def plot_curves(curves, title, xlabel='Индивидуальные градиенты', ylabel='Потеря'):
    """Показать кривые.

    curves: dict[str,(x,y)], x:(T,), y:(R,T), R — независимые запуски.
    title,xlabel,ylabel: str, название и подписи осей; значения по умолчанию
    задают бюджет и потерю. Возврат None. Полоса ±SEM, при R=1 отсутствует.
    Входы и генератор не изменяются; создаётся фигура Matplotlib.
    """
    for name,(x,y) in curves.items():
        y=np.asarray(y); mean=y.mean(axis=0); line,=plt.plot(x,mean,label=name)
        if len(y)>1:
            sem=y.std(axis=0,ddof=1)/np.sqrt(len(y));plt.fill_between(x,mean-sem,mean+sem,alpha=.15,color=line.get_color())
    plt.title(title);plt.xlabel(xlabel);plt.ylabel(ylabel);plt.legend();plt.grid();plt.tight_layout();plt.show()

def scalar_suite(gradient, step):
    """Сравнить четыре режима SGD.

    gradient,step: callable с контрактами least_squares_gradient,sgd_step.
    Возврат dict[(B:int,mode:str),ndarray(50,4096//B)]: квадраты ошибок.
    Используются локальные RNG seed=0…49. Входные callback не меняются.
    Вызывает графики и печатает итог; ошибки callback распространяются.
    """
    results={};curves={}
    for B in [1,16]:
        for mode in ['constant','mean']:
            errors=[];tracks=[]
            for seed in range(50):
                observations=np.random.default_rng(seed).choice([1.,3.],4096);w=np.zeros(1);row=[];track=[]
                for t,batch in enumerate(observations.reshape(-1,B),1):
                    w=step(w,gradient(w,np.ones((B,1)),batch),.1 if mode=='constant' else 1/t)
                    row.append(float((w[0]-2)**2));track.append(w[0])
                errors.append(row);tracks.append(track)
            e=np.array(errors);results[B,mode]=e;t=np.arange(1,len(e[0])+1)
            theory=(1-.1)**(2*t)*4+(.1/(B*1.9))*(1-(1-.1)**(2*t)) if mode=='constant' else 1/(B*t)
            curves[f'B={B}, {mode}']=(t*B,e)
            plt.plot(t*B,theory,'--',label='Теория MSE');plt.plot(t*B,e.mean(0),label='Среднее 50 запусков');plt.title(f'SGD: B={B}, {mode}');plt.xlabel('Наблюдения');plt.ylabel('MSE');plt.legend();plt.show()
            if B==1 and mode=='constant':
                plt.plot(t,tracks[0]);plt.title('Траектория SGD: seed=0, B=1, η=0.1');plt.xlabel('Обновления');plt.ylabel('x');plt.show()
    plot_curves(curves,'SGD: одинаковый бюджет наблюдений',xlabel='Наблюдения',ylabel='MSE, среднее ± SEM')
    plot_curves({k:(np.arange(1,y.shape[1]+1),y) for k,(_,y) in curves.items()},'SGD: бюджет обновлений',xlabel='Обновления',ylabel='MSE, среднее ± SEM')
    return results

def regression_suite(gradient, sgd, adam, adamw):
    """Настроить и сравнить регрессионные модели.

    gradient,sgd,adam,adamw: callable по контрактам notebook.
    Возврат dict с ключами tuning:list[(метод:str,шаг:float,λ:float,val:float)],
    selected:dict[str,(шаг,λ)], test:dict[str,ndarray(10,2)] (потеря,норма).
    Данные фиксированы; независимы RNG обучения, seed 100…102 и 0…9.
    Test не используется до фиксации настроек. Печатает таблицы и графики.
    Callback не изменяются. Нефинитные результаты получают score=inf.
    """
    rng=np.random.default_rng(20261104);scales=np.geomspace(1,10,20);true=1/(np.sqrt(20)*scales)
    def data(n):
        """Создать (X:(n,20),y:(n,)) для n:int>0; продвинуть локальный RNG."""
        X=rng.normal(size=(n,20))*scales;return X,X@true+rng.normal(size=n)
    X,y=data(64);V,z=data(128);Q,q=data(512)
    def train(method,lr,lam,seed):
        """Обучить 1000 шагов; method:str, lr>0,lam≥0,seed:int; вернуть (w:(20,),история:(21,)); локальный RNG."""
        r=np.random.default_rng(seed);w=np.zeros(20);state=(w.copy(),w.copy(),0);hist=[np.mean((X@w-y)**2)/2]
        for t in range(1,1001):
            ix=r.integers(64,size=16);g=gradient(w,X[ix],y[ix])
            if method=='SGD':w=sgd(w,g+lam*w,lr)
            elif method=='Adam+L2':w,state=adam(w,g,state,lr,l2=lam)
            else:w,state=adamw(w,g,state,lr,decay=lam)
            if t%50==0:hist.append(np.mean((X@w-y)**2)/2)
        return w,np.array(hist)
    tuning=[];selected={};test={};curves={}
    for method in ['SGD','Adam+L2','AdamW']:
        rates=[.0001,.001,.003] if method=='SGD' else [.001,.01,.03]
        rows=[]
        for lr in rates:
            for lam in [0.,.1,1.]:
                scores=[]
                for seed in [100,101,102]:
                    w,_=train(method,lr,lam,seed);value=np.mean((V@w-z)**2)/2;scores.append(value if np.isfinite(value) else np.inf)
                row=(method,lr,lam,float(np.mean(scores)));tuning.append(row);rows.append(row);print('validation',row)
        best=min(rows,key=lambda row:row[3]);selected[method]=best[1:3];values=[];hist=[]
        for seed in range(10):
            w,h=train(method,*selected[method],seed);values.append([np.mean((Q@w-q)**2)/2,np.linalg.norm(w)]);hist.append(h)
        test[method]=np.array(values);curves[method]=(np.arange(0,1001,50)*16,np.array(hist));print('Итог',method,'шаг,λ=',selected[method],'test потеря, норма: среднее',test[method].mean(0),'SEM',test[method].std(0,ddof=1)/np.sqrt(10))
        for lam in [0.,.1,1.]:
            plt.plot(rates,[next(row[3] for row in rows if row[1]==lr and row[2]==lam) for lr in rates],marker='o',label=f'λ={lam}')
        plt.xscale('log');plt.xlabel('Шаг');plt.ylabel('Validation-потеря');plt.title(method+': фиксированные λ, seed 100–102');plt.legend();plt.show()
        for lr in rates:
            plt.plot([0.,.1,1.],[next(row[3] for row in rows if row[1]==lr and row[2]==lam) for lam in [0.,.1,1.]],marker='o',label=f'шаг={lr}')
        plt.xlabel('λ');plt.ylabel('Validation-потеря');plt.title(method+': фиксированные шаги');plt.legend();plt.show()
    methods=['SGD','Adam+L2','AdamW']
    plt.bar(methods,[test[m][:,1].mean() for m in methods],yerr=[test[m][:,1].std(ddof=1)/np.sqrt(10) for m in methods],capsize=5)
    plt.axhline(float(np.linalg.norm(true)),color='gray',linestyle='--',label='Истинная норма $||w^*||_2$')
    plt.title('Сравнение норм весов на Test, среднее ± SEM');plt.ylabel('Евклидова норма');plt.legend();plt.grid(axis='y',alpha=.4);plt.show()
    plot_curves(curves,'Регрессия: выбранные настройки, B=16')
    unregularized={}
    for method in ['SGD','Adam+L2']:
        row=min((row for row in tuning if row[0]==method and row[2]==0),key=lambda row:row[3])
        histories=[train(method,row[1],0.,seed)[1] for seed in range(10)]
        unregularized[method]=(np.arange(0,1001,50)*16,np.array(histories))
    plot_curves(unregularized,'Без регуляризации: лучшие validation-шаги, B=16')
    return dict(tuning=tuning,selected=selected,test=test)

def limit_suite(sgd, adam):
    """Контрпример: sgd,adam — callback notebook; вернуть dict[str,ndarray(6000,3)].

    Столбцы: параметр до шага, эффективный шаг, R_t/t. Случайности нет.
    Старт 1, проекция [-1,1], шаг .1/√t; выводит графики, входы не меняет.
    """
    result={}
    for mode in ['SGD',.1,.999]:
        w=np.ones(1);state=(np.zeros(1),np.zeros(1),0);reg=0;rows=[]
        for t in range(1,6001):
            g=np.array([3. if t%3==1 else -1.]);lr=.1/np.sqrt(t);old=w[0];reg+=g[0]*(old+1)
            if mode=='SGD':w=sgd(w,g,lr);eff=lr
            else:
                w,state=adam(w,g,state,lr,beta1=0,beta2=mode);eff=lr/(np.sqrt(state[1][0]/(1-mode**t))+1e-8)
            w=np.clip(w,-1,1);rows.append([old,eff,reg/t])
        result[str(mode)]=np.array(rows)
    for col,label in enumerate(['Параметр до обновления','Эффективный шаг','Среднее сожаление']):
        plot_curves({k:(np.arange(1,6001),v[:,col][None,:]) for k,v in result.items()},'Цикл градиентов 3,−1,−1',xlabel='Обновления',ylabel=label)
    return result

def saddle_suite(gradient,hessian,sgd,adam,search,escape):
    """Сравнить выход из седла.

    Шесть callable соответствуют контрактам notebook. Возврат dict[(старт:str,
    метод:str),list[dict]]; запись: trajectory:(K,2), budget:(K,), loss:(K,),
    exit:float (бюджет выхода или NaN), final:(3,) (F,||∇F||,λ_min).
    Бюджет 8192 учитывает все батчевые градиенты поиска, B=16.
    Диагностика использует отдельные точные производные студента и в бюджет
    обучения не входит. RNG локальные, seed 0…9; аргументы не изменяются.
    """
    results={}
    def objective(z,xi):
        """Потеря среднего: z:(2,),xi:(B,); вернуть float, входы не менять."""
        return float(np.mean(xi)*np.cos(z[0])+z[1]**2/2)
    for label,start in [('седло',[0.,0.]),('рядом',[.001,.2])]:
        for method in ['SGD','Adam','SGD+NEON']:
            runs=[]
            for seed in range(10):
                rng=np.random.default_rng(seed);noise=np.random.default_rng(10000+seed);z=np.array(start);state=(np.zeros(2),np.zeros(2),0);budget=0;traj=[z.copy()];cost=[0];losses=[objective(z,[1.])];first=np.nan
                while budget+16<=8192:
                    xi=rng.choice([.5,1.5],16);g=gradient(z,xi);budget+=16
                    if method=='SGD+NEON' and np.linalg.norm(g)<=.001 and budget+16*62<=8192:
                        def fun(a):
                            """Фиксированный батч: a:(2,); вернуть float без изменения состояния."""
                            return objective(a,xi)
                        def grad(a):
                            """a:(2,); вернуть градиент (2,), увеличить бюджет на 16."""
                            nonlocal budget
                            budget+=16;return gradient(a,xi)
                        u=noise.normal(size=2);u*=.001/np.linalg.norm(u);u=search(z,fun,grad,u)
                        if np.linalg.norm(u)==0:break
                        z=escape(z,u,.25,int(noise.choice([-1,1])))
                    elif method=='Adam':z,state=adam(z,g,state,.01)
                    else:z=sgd(z,g,.1)
                    value=objective(z,[1.]);traj.append(z.copy());cost.append(budget);losses.append(value)
                    if np.isnan(first) and value<=0:first=budget
                final=np.array([objective(z,[1.]),np.linalg.norm(gradient(z,np.array([1.]))),np.linalg.eigvalsh(hessian(z))[0]])
                runs.append(dict(trajectory=np.array(traj),budget=np.array(cost),loss=np.array(losses),exit=first,final=final))
            results[label,method]=runs;exits=np.array([r['exit'] for r in runs]);print(label,method,'выходов',np.isfinite(exits).sum(),'/10; медиана успешных',np.nanmedian(exits) if np.isfinite(exits).any() else np.nan,'итог F,норма,λ_min',np.mean([r['final'] for r in runs],axis=0))
        grid=np.linspace(-3.5,3.5,150);xx,yy=np.meshgrid(grid,grid);plt.contour(xx,yy,np.cos(xx)+yy**2/2,levels=20)
        for method in ['SGD','Adam','SGD+NEON']:
            a=results[label,method][0]['trajectory'];plt.plot(a[:,0],a[:,1],label=method)
        plt.title(label+': траектории seed=0, B=16');plt.xlabel('x');plt.ylabel('y');plt.legend();plt.show()
        checkpoints=np.arange(0,8193,16)
        for metric in ['loss','norm']:
            curves={}
            for method in ['SGD','Adam','SGD+NEON']:
                rows=[]
                for run in results[label,method]:
                    vals=run['loss'] if metric=='loss' else np.array([np.linalg.norm(gradient(z,np.array([1.]))) for z in run['trajectory']])
                    ids=np.searchsorted(run['budget'],checkpoints,side='right')-1;rows.append(vals[ids])
                curves[method]=(checkpoints,np.array(rows))
            plot_curves(curves,label+': B=16, среднее ± SEM',ylabel='F' if metric=='loss' else 'Норма ∇F')
    for anchor in [np.zeros(2),np.array([np.pi,0])]:
        for radius in [0.,.001]:
            curv=[]
            for seed in range(10):
                rng=np.random.default_rng(seed);xi=rng.choice([.5,1.5],16);u=rng.normal(size=2);u*=radius/np.linalg.norm(u)
                u=search(anchor,lambda z:objective(z,xi),lambda z:gradient(z,xi),u)
                curv.append(float(u@hessian(anchor)@u/(u@u)) if np.linalg.norm(u)>0 else np.nan)
            print('Контроль якорь',anchor,'радиус',radius,'кривизны (NaN: направление не найдено)',curv)
    return results
