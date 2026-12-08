"""Timing and missingness checks for the new interaction screen."""

import numpy as np
import pandas as pd
import pytest

from fx_forecasting.evaluation.literature_screen import add_stress_interactions, fit_linear


def table():
    index=pd.MultiIndex.from_product([pd.period_range("2000-01",periods=60,freq="M"),["A","B","C"]],names=["period","currency"])
    rng=np.random.default_rng(14)
    d=pd.DataFrame({"fx_change_1m":rng.normal(size=len(index)),"rate_diff":rng.normal(size=len(index)),
                    "inflation_diff":rng.normal(size=len(index)),"target":rng.normal(size=len(index)),
                    "rate_diff_carried":0.,"inflation_diff_carried":0.},index=index)
    return d


def test_interactions_use_contemporaneous_values_and_leave_unknowns_missing():
    d=table();d.loc[(pd.Period("2000-01","M"),"A"),"rate_diff"]=np.nan
    out=add_stress_interactions(d,minimum_currencies=3)
    first=d.loc["2000-01","fx_change_1m"].abs().median()
    assert out.loc["2000-01","global_fx_stress_proxy"].eq(first).all()
    assert np.isnan(out.loc[(pd.Period("2000-01","M"),"A"),"rate_diff_x_global_fx_stress"])
    np.testing.assert_allclose(out.inflation_diff_x_global_fx_stress,out.inflation_diff*out.global_fx_stress_proxy)


def test_future_data_cannot_change_earlier_stress_or_interactions():
    d=table();changed=d.copy();future=d.index.get_level_values("period")>pd.Period("2002-12","M")
    changed.loc[future,["fx_change_1m","rate_diff","inflation_diff"]]=1e9
    a=add_stress_interactions(d,minimum_currencies=3);b=add_stress_interactions(changed,minimum_currencies=3)
    pd.testing.assert_frame_equal(a.loc[~future],b.loc[~future])


def test_stress_requires_enough_current_observations():
    d=table();d.loc[(pd.Period("2000-01","M"),"A"),"fx_change_1m"]=np.nan
    out=add_stress_interactions(d,minimum_currencies=3)
    assert out.loc["2000-01","global_fx_stress_proxy"].isna().all()
    assert out.loc["2000-01","inflation_diff_x_global_fx_stress"].isna().all()


@pytest.mark.parametrize("family",["ridge","elastic_net"])
def test_fitted_models_ignore_future_values_availability_and_outcomes(family):
    d=add_stress_interactions(table(),minimum_currencies=3)
    train=d.index.get_level_values("period")<=pd.Period("2003-06","M")
    changed=d.copy();changed.loc[~train,["rate_diff","inflation_diff","target"]]=1e9
    columns=("rate_diff","inflation_diff","global_fx_stress_proxy","rate_diff_x_global_fx_stress")
    a=fit_linear(d,train,columns,family=family,penalty=.1)
    b=fit_linear(changed,train,columns,family=family,penalty=.1)
    np.testing.assert_array_equal(a.estimator.coef_,b.estimator.coef_)
    np.testing.assert_array_equal(a.predict(d),b.predict(d))
