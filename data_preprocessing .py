import pandas as pd
import numpy as np

FACTOR_LABES = ['niq_su', 'ret_6_1', 'ret_12_1', 'saleq_su', 'tax_gr1a', 'ni_inc8q', 'prc_highprc_252d', 'resff3_6_1', 'resff3_12_1', 'be_me', 'debt_me', 'at_me', 'ret_60_12', 'ni_me', 'fcf_me', 'div12m_me', 'eqpo_me', 'eqnpo_me', 'sale_gr3', 'sale_gr1', 'ebitda_mev', 'sale_me', 'ocf_me', 'ival_me', 'bev_mev', 'netdebt_me', 'eq_dur', 'capex_abn', 'at_gr1', 'ppeinv_gr1a', 'noa_at', 'noa_gr1a', 'lnoa_gr1a', 'capx_gr1', 'capx_gr2', 'capx_gr3', 'chcsho_12m', 'eqnpo_12m', 'debt_gr3', 'inv_gr1', 'inv_gr1a', 'oaccruals_at', 'taccruals_at', 'cowc_gr1a', 'coa_gr1a', 'col_gr1a', 'nncoa_gr1a', 'ncoa_gr1a', 'ncol_gr1a', 'nfna_gr1a', 'sti_gr1a', 'lti_gr1a', 'fnl_gr1a', 'be_gr1a', 'oaccruals_ni', 'taccruals_ni', 'netis_at', 'eqnetis_at', 'dbnetis_at', 'niq_be', 'niq_be_chg1', 'niq_at', 'niq_at_chg1', 'ebit_bev', 'ebit_sale', 'sale_bev', 'at_turnover', 'gp_at', 'gp_atl1', 'ope_be', 'ope_bel1', 'op_at', 'op_atl1', 'cop_at', 'cop_atl1', 'f_score', 'o_score', 'z_score', 'pi_nix', 'at_be', 'saleq_gr1', 'rd_me', 'rd_sale', 'opex_at', 'emp_gr1', 'rd5_at', 'age', 'dsale_dinv', 'dsale_drec', 'dgp_dsale', 'dsale_dsga', 'sale_emp_gr1', 'tangibility', 'kz_index', 'ocfq_saleq_std', 'cash_at', 'ni_ar1', 'ni_ivol', 'earnings_variability', 'aliq_at', 'aliq_mat', 'seas_1_1an', 'seas_1_1na', 'seas_2_5an', 'seas_2_5na', 'seas_6_10an', 'seas_6_10na', 'seas_11_15an', 'seas_11_15na', 'seas_16_20an', 'seas_16_20na', 'market_equity', 'ivol_ff3_21d', 'ivol_capm_252d', 'ivol_capm_21d', 'ivol_hxz4_21d', 'rvol_21d', 'beta_60m', 'betabab_1260d', 'beta_dimson_21d', 'turnover_126d', 'turnover_var_126d', 'dolvol_126d', 'dolvol_var_126d', 'prc', 'ami_126d', 'zero_trades_21d', 'zero_trades_126d', 'zero_trades_252d', 'rmax1_21d', 'rskew_21d', 'iskew_capm_21d', 'iskew_ff3_21d', 'iskew_hxz4_21d', 'coskew_21d', 'ret_1_0', 'betadown_252d', 'bidaskhl_21d', 'ret_3_1', 'ret_9_1', 'ret_12_7', 'corr_1260d', 'rmax5_21d', 'rmax5_rvol_21d', 'ni_be', 'ocf_at', 'ocf_at_chg1', 'mispricing_perf', 'mispricing_mgmt', 'qmj', 'qmj_prof', 'qmj_growth', 'qmj_safety']
def cross_sectional_rank_mapping(data):
    df_ranked = data.copy()
    feature_columns = FACTOR_LABES
    unique_dates = df_ranked["eom"].unique()
    
    for date in unique_dates:

        date_mask = df_ranked["eom"] == date
        current_period_data = df_ranked[date_mask]
        
        for feature in feature_columns:
            feature_values = current_period_data[feature]

            non_null_mask = feature_values.notna()
            
            if non_null_mask.sum() > 0: 
                ranks = feature_values[non_null_mask].rank(method='average')
                n = len(ranks)
                if n > 1:
                    normalized_ranks = (ranks - 1) / (n - 1)  # [0,1]
                    mapped_values = 2 * normalized_ranks - 1   # [-1,1]
                else:
                    mapped_values = pd.Series([0.0], index=ranks.index)
    
                df_ranked[feature] = df_ranked[feature].astype(float)
                df_ranked.loc[non_null_mask[non_null_mask].index, feature] = mapped_values
            else:
                pass
    
    return df_ranked

def cross_sectional_median_imputation(data):
    df_imputed = data.copy()
    feature_columns = FACTOR_LABES + ["me"]
    df_imputed = df_imputed.sort_values(by="eom")
    
    unique_periods = sorted(df_imputed["eom"].unique())
    
    for i,current_period in enumerate(unique_periods):
        
        period_mask = df_imputed["eom"] == current_period
        period_data = df_imputed[period_mask]
        
        for feature in feature_columns:
            if period_data[feature].isnull().any():
                
                cross_sectional_median = period_data[feature].median(skipna=True)
                
                if pd.isna(cross_sectional_median):
                    if i > 0:
                        previous_period = unique_periods[i-1]
                        previous_data = df_imputed[df_imputed["eom"] == previous_period]
                        cross_sectional_median = previous_data[feature].median(skipna=True)
                    
                    if pd.isna(cross_sectional_median):
                        historical_mask = df_imputed["eom"] < current_period
                        if historical_mask.any():
                            cross_sectional_median = df_imputed[historical_mask][feature].median(skipna=True)
                
                    if pd.isna(cross_sectional_median):
                        cross_sectional_median = 0
                
                missing_mask = period_mask & df_imputed[feature].isnull()
                df_imputed.loc[missing_mask, feature] = cross_sectional_median
    
    return df_imputed



if __name__ == "__main__":
    df1 = pd.read_csv("./data/CHN_2010-2024.csv",low_memory
                      =False,encoding = "utf-8")
    df1 = df1.set_index("id")
    FACTOR_tem = FACTOR_LABES + ["ff49","me","ret_exc_lead1m","eom"]
    data = df1[FACTOR_tem]
    data_clean = cross_sectional_rank_mapping(data)
    data_input = cross_sectional_median_imputation(data_clean)
    data_input = data_input.dropna(subset="ret_exc_lead1m")
    data_input.to_csv("./data/CHN_stand.csv")






















































