import numpy as np
import pytest
from fx_forecasting.models.deep_networks import fit_deep,initialize,loss_and_grad
from fx_forecasting.models.networks import fit_network,_pack_individual_rows


@pytest.mark.parametrize('architecture',['shared','embedding','individual'])
@pytest.mark.parametrize('layers',[(3,2),(3,2,2)])
def test_all_layer_and_embedding_gradients(architecture,layers):
    rng=np.random.default_rng(7);x=rng.normal(size=(7,2));y=rng.normal(size=7)
    ids=np.array([0,0,0,2,2,2,2]);weights=np.arange(1.,8.)
    params=initialize(architecture,2,4,layers,2,4)
    packed=_pack_individual_rows(x,y,ids,weights,4) if architecture=='individual' else None
    objective,grad=loss_and_grad(params,x,y,ids,weights,architecture,.03,packed)
    assert np.isfinite(objective)
    for name,array in params.items():
        for index in np.ndindex(array.shape):
            value=array[index];eps=1e-6
            array[index]=value+eps;high=loss_and_grad(params,x,y,ids,weights,architecture,.03,packed)[0]
            array[index]=value-eps;low=loss_and_grad(params,x,y,ids,weights,architecture,.03,packed)[0]
            array[index]=value
            assert grad[name][index]==pytest.approx((high-low)/(2*eps),abs=2e-7,rel=2e-5)


@pytest.mark.parametrize('architecture',['shared','embedding','individual'])
def test_depth_one_matches_frozen_shallow_model(architecture):
    rng=np.random.default_rng(9);x=rng.normal(size=(10,3));ids=np.repeat([0,2],5);y=rng.normal(size=10)
    settings=dict(n_currencies=4,epochs=7,seed=9,sample_weight=np.arange(1.,11.))
    shallow=fit_network(x,y,ids,architecture,hidden=8,**settings)
    generic=fit_deep(x,y,ids,architecture,hidden_layers=(8,),**settings)
    np.testing.assert_allclose(generic.predict(x,ids),shallow.predict(x,ids),atol=1e-10,rtol=1e-10)
    assert generic.parameter_count==shallow.parameter_count


@pytest.mark.parametrize('layers',[(4,3),(4,3,2)])
def test_individual_banks_stay_independent_with_clipping(layers):
    x=np.array([[-1.],[0.],[1.],[-1.],[1.]])
    ids=np.array([0,0,0,2,2]);y=np.array([.25,1.,-2.,.8,-.4])
    settings=dict(n_currencies=4,epochs=8,hidden_layers=layers,gradient_clip=.03,seed=3)
    original=fit_deep(x,y,ids,'individual',**settings)
    changed=fit_deep(x,np.where(ids==2,300*y,y),ids,'individual',**settings)
    initial=initialize('individual',1,4,layers,0,3)
    for name in original.parameters:
        np.testing.assert_array_equal(original.parameters[name][0],changed.parameters[name][0])
        np.testing.assert_array_equal(original.parameters[name][1],initial[name][1])
    assert not np.array_equal(original.predict(x[ids==2],ids[ids==2]),changed.predict(x[ids==2],ids[ids==2]))


@pytest.mark.parametrize('architecture',['shared','embedding','individual'])
def test_validation_restores_checkpoint_without_affecting_training(architecture):
    x=np.zeros((6,2));ids=np.zeros(6,dtype=int);y=np.ones(6);w=np.arange(1.,7.)
    settings=dict(n_currencies=1,hidden_layers=(4,3),learning_rate=.03,seed=8)
    early=fit_deep(x,y,ids,architecture,epochs=10,patience=2,validation=(x,-y,ids,w),**settings)
    fixed=fit_deep(x,y,ids,architecture,epochs=1,**settings)
    assert early.best_epoch==1
    for name in fixed.parameters:np.testing.assert_array_equal(early.parameters[name],fixed.parameters[name])


@pytest.mark.parametrize('architecture',['shared','embedding','individual'])
def test_tiny_nonlinear_training_set_can_be_learned(architecture):
    x=np.array([[-1.],[-.5],[.5],[1.]])
    ids=np.zeros(4,dtype=int);y=x[:,0]**2-.4
    model=fit_deep(x,y,ids,architecture,n_currencies=1,hidden_layers=(16,8),
                   epochs=350,learning_rate=.02,l2=0,seed=6)
    assert np.mean((model.predict(x,ids)-y)**2)<.002


def test_invalid_layout_and_untrained_id_are_rejected():
    x=np.ones((4,2));ids=np.zeros(4,dtype=int);y=np.arange(4.)
    for layout in [(),(0,),(2,-1),(True,2)]:
        with pytest.raises(ValueError):fit_deep(x,y,ids,'shared',n_currencies=2,hidden_layers=layout)
    model=fit_deep(x,y,ids,'embedding',n_currencies=2,epochs=1)
    with pytest.raises(ValueError,match='untrained IDs'):model.predict(x,ids+1)


@pytest.mark.parametrize('horizon,credit',[(1,False),(12,True)])
def test_post_2009_data_cannot_change_calibration(horizon,credit):
    import importlib.util
    from pathlib import Path
    import pandas as pd
    from fx_forecasting.evaluation.backtest import feature_names,CARRIES
    path=Path(__file__).resolve().parents[1]/'scripts/run_deep_neural.py'
    spec=importlib.util.spec_from_file_location('deep_runner_test',path)
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    index=pd.MultiIndex.from_product([pd.period_range('2001-01','2012-12',freq='M'),['AAA','BBB']],names=['period','currency'])
    rng=np.random.default_rng(41)
    table=pd.DataFrame(rng.normal(size=(len(index),len(feature_names(True)))),index=index,columns=feature_names(True))
    for name in CARRIES:table[name]=0.
    table['eligible_input']=True
    table[f'target_{horizon}m']=rng.normal(size=len(index))
    config={'initial_fit_end':'2007-12','minimum_training_rows':36,'validation_start':'2008-01','validation_target_end':'2009-12'}
    before=runner.calibration_data(table,horizon,credit,config,['AAA','BBB'])
    changed=table.copy();future=index.get_level_values('period')>=pd.Period('2010-01','M')
    changed.loc[future,list(feature_names(True))+[f'target_{horizon}m']]=1e9
    after=runner.calibration_data(changed,horizon,credit,config,['AAA','BBB'])
    for key in ['x','y','ids','weights','xv','yv','iv','wv','actual']:np.testing.assert_array_equal(before[key],after[key])
    assert before['design'].metadata()==after['design'].metadata()
    assert before['latest_training_endpoint']<='2007-12'
    assert before['latest_validation_endpoint']<='2009-12'
