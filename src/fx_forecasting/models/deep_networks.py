"""Isolated multilayer tanh networks; preserve the original shallow implementation."""
from dataclasses import dataclass
import numpy as np
from .networks import (_validate_data, _validate_inputs, _require_trained_ids,
                       _normalized_weights, _pack_individual_rows, _clip_gradients)


def initialize(architecture,n_features,n_currencies,layers,embedding_dim,seed):
    rng=np.random.default_rng(seed)
    dims=[n_features+(embedding_dim if architecture=='embedding' else 0),*layers,1]
    bank=(n_currencies,) if architecture=='individual' else ()
    params={}
    for i,(incoming,outgoing) in enumerate(zip(dims,dims[1:])):
        bound=np.sqrt(6/(incoming+outgoing))
        params[f'w{i}']=rng.uniform(-bound,bound,(*bank,incoming,outgoing))
        params[f'b{i}']=np.zeros((*bank,outgoing))
    if architecture=='embedding':params['embedding']=rng.normal(0,.1,(n_currencies,embedding_dim))
    return params


def forward(params,x,ids,architecture):
    a=np.column_stack([x,params['embedding'][ids]]) if architecture=='embedding' else x
    cache=[a]
    count=sum(k.startswith('w') for k in params)
    for i in range(count):
        if architecture=='individual':
            a=np.einsum('ni,nij->nj',a,params[f'w{i}'][ids])+params[f'b{i}'][ids]
        else:a=a@params[f'w{i}']+params[f'b{i}']
        if i<count-1:a=np.tanh(a)
        cache.append(a)
    return a.ravel(),cache


def loss_and_grad(params,x,y,ids,weights,architecture,l2,packed=None):
    count=sum(k.startswith('w') for k in params)
    grads={k:np.zeros_like(v) for k,v in params.items()}
    if architecture=='individual':
        cache=[packed.x];a=packed.x
        for i in range(count):
            a=a@params[f'w{i}']+params[f'b{i}'][:,None,:]
            if i<count-1:a=np.tanh(a)
            cache.append(a)
        error=a.squeeze(-1)-packed.y
        loss=float((packed.weights*error**2).sum())
        delta=(2*packed.weights*error)[...,None]
        for i in reversed(range(count)):
            grads[f'w{i}']=cache[i].swapaxes(1,2)@delta
            grads[f'b{i}']=delta.sum(axis=1)
            if i:delta=(delta@params[f'w{i}'].swapaxes(1,2))*(1-cache[i]**2)
        for i in range(count):
            w=params[f'w{i}'][packed.active]
            loss+=l2*float((w*w).sum())
            grads[f'w{i}'][packed.active]+=2*l2*w
        return loss,grads
    prediction,cache=forward(params,x,ids,architecture)
    normalized=_normalized_weights(weights)
    error=prediction-y;loss=float(normalized@(error**2))
    delta=(2*normalized*error)[:,None]
    for i in reversed(range(count)):
        grads[f'w{i}']=cache[i].T@delta
        grads[f'b{i}']=delta.sum(axis=0)
        previous=delta@params[f'w{i}'].T
        if i:delta=previous*(1-cache[i]**2)
        elif architecture=='embedding':
            for k,column in enumerate(previous[:,x.shape[1]:].T):
                grads['embedding'][:,k]=np.bincount(ids,weights=column,minlength=len(params['embedding']))
    for i in range(count):
        w=params[f'w{i}'];loss+=l2*float((w*w).sum());grads[f'w{i}']+=2*l2*w
    if architecture=='embedding':
        active=np.unique(ids);emb=params['embedding'][active]
        loss+=l2*float((emb*emb).sum());grads['embedding'][active]+=2*l2*emb
    return loss,grads


@dataclass
class DeepNetwork:
    architecture:str
    hidden_layers:tuple
    n_features:int
    n_currencies:int
    embedding_dim:int
    trained_currency_ids:tuple
    parameters:dict
    history:list
    best_epoch:int

    @property
    def parameter_count(self):return sum(p.size for p in self.parameters.values())

    def predict(self,x,currency_ids):
        x,ids=_validate_inputs(x,currency_ids,self.n_currencies)
        if x.shape[1]!=self.n_features:raise ValueError('Feature count differs from fitted network')
        _require_trained_ids(ids,self.trained_currency_ids)
        prediction=forward(self.parameters,x,ids,self.architecture)[0]
        if not np.isfinite(prediction).all():raise FloatingPointError('Nonfinite prediction')
        return prediction


def fit_deep(x,y,ids,architecture,*,n_currencies,hidden_layers=(16,8),embedding_dim=2,
             epochs=40,learning_rate=.01,l2=.001,seed=0,sample_weight=None,
             validation=None,patience=10,gradient_clip=5.,record_history=False):
    if architecture not in ('shared','embedding','individual'):raise ValueError('Unknown architecture')
    layers=tuple(hidden_layers)
    if not layers or any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or v<1 for v in layers):
        raise ValueError('Hidden layers must contain positive integers')
    for name,value in [('n_currencies',n_currencies),('epochs',epochs),('patience',patience)]:
        if isinstance(value,bool) or not isinstance(value,(int,np.integer)) or value<1:raise ValueError(name)
    if not np.isfinite(learning_rate) or learning_rate<=0:raise ValueError('learning_rate')
    if not np.isfinite(l2) or l2<0:raise ValueError('l2')
    if not np.isfinite(gradient_clip) or gradient_clip<=0:raise ValueError('gradient_clip')
    if architecture=='embedding' and (not isinstance(embedding_dim,int) or embedding_dim<1):raise ValueError('embedding_dim')
    embedding_dim=embedding_dim if architecture=='embedding' else 0
    x,y,ids,weights=_validate_data(x,y,ids,sample_weight,n_currencies)
    trained=tuple(map(int,np.unique(ids)))
    if validation is not None:
        xv,yv,iv,wv=_validate_data(*validation,n_currencies)
        if xv.shape[1]!=x.shape[1]:raise ValueError('Validation feature count')
        _require_trained_ids(iv,trained);wv=_normalized_weights(wv)
    params=initialize(architecture,x.shape[1],n_currencies,layers,embedding_dim,seed)
    moments={k:np.zeros_like(v) for k,v in params.items()}
    variances={k:np.zeros_like(v) for k,v in params.items()}
    packed=_pack_individual_rows(x,y,ids,weights,n_currencies) if architecture=='individual' else None
    divisor=len(trained) if packed is not None else 1
    history=[];best=np.inf;best_epoch=epochs;best_params=None
    for epoch in range(1,epochs+1):
        loss,grads=loss_and_grad(params,x,y,ids,weights,architecture,l2,packed)
        if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in grads.values()):
            raise FloatingPointError('Nonfinite training objective/gradients')
        _clip_gradients(grads,gradient_clip,n_currencies if packed is not None else 1)
        for name,g in grads.items():
            moments[name]=.9*moments[name]+.1*g
            variances[name]=.999*variances[name]+.001*g*g
            params[name]-=learning_rate*(moments[name]/(1-.9**epoch))/(np.sqrt(variances[name]/(1-.999**epoch))+1e-8)
        val=None
        if validation is not None:
            val=float(wv@((forward(params,xv,iv,architecture)[0]-yv)**2))
            if not np.isfinite(val):raise FloatingPointError('Nonfinite validation MSE')
            if val<best:
                best=val;best_epoch=epoch;best_params={k:v.copy() for k,v in params.items()}
        if validation is not None or record_history or epoch==epochs:
            train_mse=float(_normalized_weights(weights)@((forward(params,x,ids,architecture)[0]-y)**2)) if validation is not None or record_history else None
            history.append({'epoch':epoch,'train_loss':loss/divisor,'train_mse':train_mse,'validation_mse':val})
        if validation is not None and epoch-best_epoch>=patience:break
    if best_params is not None:params=best_params
    return DeepNetwork(architecture,layers,x.shape[1],n_currencies,embedding_dim,trained,params,history,best_epoch)
