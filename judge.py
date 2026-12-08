import sys, json, importlib.util, contextlib, io, traceback, math, ast
level,path=sys.argv[1:]
results=[]
def check(name,fn):
    try: fn(); results.append({'name':name,'ok':True})
    except Exception as e: results.append({'name':name,'ok':False,'detail':f'{type(e).__name__}: {str(e)[:400]}'})
def eq(a,b):
    import torch
    torch.testing.assert_close(torch.as_tensor(a),torch.as_tensor(b),rtol=1e-5,atol=1e-6,check_dtype=False)
def emit(d): print('ARENA_RESULT:'+json.dumps(d,ensure_ascii=False))
try:
    import torch
    torch.manual_seed(81); torch.set_num_threads(1)
    source=open(path,encoding='utf-8').read(); tree=ast.parse(source)
    banned={'euler':{'odeint','solve_ivp','odeint_adjoint','odeint_event'},'attention':{'MultiheadAttention','multi_head_attention_forward','scaled_dot_product_attention'},'lora':{'peft','get_peft_model'},'grad':set()}[level]
    for n in ast.walk(tree):
        if (isinstance(n,ast.Attribute) and n.attr in banned) or (isinstance(n,ast.Name) and n.id in banned) or (isinstance(n,ast.alias) and any(x in banned for x in n.name.split('.'))): raise ValueError('禁止使用现成核心 API')
    spec=importlib.util.spec_from_file_location('submission',path); m=importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(m)
        if level=='euler':
            f=m.euler_solve
            check('恒定速度：正向 / 反向',lambda:(eq(f(lambda x,t:2,0.,0.,1.,4),2.),eq(f(lambda x,t:2,0.,1.,0.,4),-2.)))
            check('时变速度：左端点取样',lambda:(eq(f(lambda x,t:t,0.,0.,1.,2),.25),eq(f(lambda x,t:t,0.,1.,0.,2),-.75)))
            check('状态依赖：任意区间和步数',lambda:eq(f(lambda x,t:x,1.,2.,3.,3),(1+1/3)**3))
            def tensor():
                x=torch.randn(2,16,7); copy=x.clone(); y=f(lambda x,t:2*x,x,1.,0.,8); eq(y,x*(.75**8)); eq(x,copy); assert y.shape==x.shape
            check('动作 Tensor / 不修改输入',tensor)
            def npcheck():
                import numpy as np
                x=np.array([1.,3.,-2.]); y=f(lambda x,t:x+t,x,0.,0.,3); assert isinstance(y,np.ndarray); eq(y,x)
            check('NumPy 与零时间区间',npcheck)
            def invalid():
                try: f(lambda x,t:x,1.,0.,1.,0)
                except ValueError: return
                raise AssertionError('num_steps=0 应抛 ValueError')
            check('非法步数',invalid)
        elif level=='attention':
            f=m.attention
            def case(b,l,s,d,h,mask=False):
                q=torch.randn(b,l,d,requires_grad=True); k=torch.randn(b,s,d); v=torch.randn(b,s,d)
                mk=(torch.rand(b,1,l,s)>.3) if mask else None
                if mk is not None: mk[...,0]=True
                def heads(z): return z.reshape(b,-1,h,d//h).transpose(1,2)
                ref=torch.nn.functional.scaled_dot_product_attention(heads(q),heads(k),heads(v),attn_mask=mk).transpose(1,2).reshape(b,l,d)
                out=f(q,k,v,h,mk); eq(out,ref); g=torch.autograd.grad(out.sum(),q)[0]; gr=torch.autograd.grad(ref.sum(),q)[0]; eq(g,gr)
            check('Self Attention / 4 heads',lambda:case(2,5,5,32,4))
            check('Cross Attention / 不等序列长度',lambda:case(3,4,7,24,3))
            check('布尔 Mask / 梯度',lambda:case(2,3,6,16,2,True))
            check('单 Head / 非固定维度',lambda:case(1,2,5,10,1))
            def full():
                q=torch.randn(1,2,8); k=torch.randn(1,3,8); v=torch.randn(1,3,8); mask=torch.zeros(1,1,2,3,dtype=torch.bool); eq(f(q,k,v,2,mask),torch.zeros_like(q))
            check('全遮挡行输出零（非 NaN）',full)
        elif level=='lora':
            def case(i,o,r,alpha):
                obj=m.LoRALinear(i,o,r,alpha); assert isinstance(obj,torch.nn.Module)
                assert obj.weight.shape==(o,i) and obj.A.shape==(r,i) and obj.B.shape==(o,r)
                assert not obj.weight.requires_grad and obj.A.requires_grad and obj.B.requires_grad
                assert sum(p.numel() for p in obj.parameters() if p.requires_grad)==r*(i+o)
                x=torch.randn(2,4,i); eq(obj(x),x@obj.weight.T)
                with torch.no_grad(): obj.B.normal_()
                ref=x@(obj.weight+alpha/r*(obj.B@obj.A)).T; eq(obj(x),ref); eq(obj.merged_weight(),obj.weight+alpha/r*(obj.B@obj.A))
                obj(x).square().mean().backward(); assert obj.weight.grad is None and obj.A.grad is not None and obj.B.grad is not None
            check('非方阵 / 零增量初始化 / 合并 / 梯度',lambda:case(7,11,3,6))
            check('变式：不同秩与缩放',lambda:case(16,5,2,3))
        else:
            f=m.probe
            for mode,expect in [('freeze',(True,False,True)),('detach',(False,False,True)),('no_grad',(False,False,True)),('normal',(True,True,True))]:
                def case(mode=mode,expect=expect):
                    up=torch.nn.Linear(3,4,bias=False); mid=torch.nn.Linear(4,4,bias=False); down=torch.nn.Linear(4,2,bias=False); x=torch.randn(2,3)
                    loss=f(up,mid,down,x,mode); assert loss.ndim==0; assert loss.requires_grad; assert all(p.grad is None for layer in (up,mid,down) for p in layer.parameters()),'probe 不应自行 backward'; loss.backward(); actual=tuple(layer.weight.grad is not None for layer in (up,mid,down)); assert actual==expect,f'梯度存在性 {actual} != {expect}'
                    if mode=='freeze': assert not mid.weight.requires_grad
                    else: assert mid.weight.requires_grad
                check(mode+' 梯度路径',case)
    emit({'tests':results})
except Exception as e: emit({'error':traceback.format_exc()[-2500:]})
