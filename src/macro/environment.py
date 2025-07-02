from xbbg import blp
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler, QuantileTransformer, quantile_transform, robust_scale
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline, make_pipeline
import statsmodels.api as sm

start_date = '2000-01-01'
price_indicators = [
    'PCE CYOY Index',
    'PCE DEFY Index',
]
labor_indicators = [
    'NFP TCH Index',
    'USURTOT Index',
]
activity_indicators = [
    # 'IP  YOY Index',
    'CPTICHNG Index',
    'NAPMPMI Index'
]

def get_df(indicators):
    df = blp.bdh(indicators, start_date=start_date,).droplevel(1, 1)
    dates_df = blp.bdh(indicators, 'ECO_RELEASE_DT', start_date=start_date,).droplevel(1, 1).dropna().astype(int).astype('str')
    idx = df.index.intersection(dates_df.index)
    df = df.loc[idx]
    dates_df = dates_df.loc[idx]
    assert  dates_df.shape[1] == df.shape[1], "Dates and dataframes do not match in shape"
    new_df = []
    for col in df.columns:
        new_df.append(pd.Series(df[col].values, index=pd.to_datetime(dates_df[col]), name=col))
    new_df = pd.concat(new_df, axis=1).ffill()
    #keep lastest duplicated index
    new_df = new_df.loc[~new_df.index.duplicated(keep='last')]
    return new_df

def get_all_indicators_df():
    price_df = get_df(price_indicators).dropna()
    labor_df_ = get_df(labor_indicators).dropna()
    activity_df = get_df(activity_indicators).dropna()
    labor_df = labor_df_.copy()
    labor_df['USURTOT Index'] = np.log(np.log(np.log(labor_df['USURTOT Index'])))
    labor_df['NFP TCH Index'] = labor_df['NFP TCH Index'].clip(-500, 1000)
    labor_df = labor_df.rename(columns={
        'USURTOT Index': 'USURTOT LogLogLog',
        'NFP TCH Index': 'NFP TCH Clipped'
    })
    all_indicators_df = pd.concat([price_df, labor_df, activity_df], axis=1).ffill().dropna()
    return all_indicators_df

def get_all_indicators_df_components(n_components=2):
    all_indicators_df = get_all_indicators_df()
    pipe = make_pipeline(StandardScaler(), PCA(n_components=n_components))
    all_indicators_df_components = pd.DataFrame(
        data=pipe.fit_transform(all_indicators_df), 
        index=pd.to_datetime(all_indicators_df.index), 
        columns=[f'All PC{i+1}' for i in range(pipe[-1].n_components_)]
        )
    return all_indicators_df_components

