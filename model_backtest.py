import lightgbm as lgb
import pandas as pd
import numpy as np
from scipy import stats
from scipy.linalg import inv
import lightgbm.sklearn
import sklearn
from sklearn.model_selection import ParameterGrid
import random
from deap import base, creator, tools, algorithms
import sys
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
random.seed(42)

FACTOR_LABES = ['niq_su', 'ret_6_1', 'ret_12_1', 'saleq_su', 'tax_gr1a', 'ni_inc8q', 'prc_highprc_252d', 'resff3_6_1', 'resff3_12_1', 'be_me', 'debt_me', 'at_me', 'ret_60_12', 'ni_me', 'fcf_me', 'div12m_me', 'eqpo_me', 'eqnpo_me', 'sale_gr3', 'sale_gr1', 'ebitda_mev', 'sale_me', 'ocf_me', 'ival_me', 'bev_mev', 'netdebt_me', 'eq_dur', 'capex_abn', 'at_gr1', 'ppeinv_gr1a', 'noa_at', 'noa_gr1a', 'lnoa_gr1a', 'capx_gr1', 'capx_gr2', 'capx_gr3', 'chcsho_12m', 'eqnpo_12m', 'debt_gr3', 'inv_gr1', 'inv_gr1a', 'oaccruals_at', 'taccruals_at', 'cowc_gr1a', 'coa_gr1a', 'col_gr1a', 'nncoa_gr1a', 'ncoa_gr1a', 'ncol_gr1a', 'nfna_gr1a', 'sti_gr1a', 'lti_gr1a', 'fnl_gr1a', 'be_gr1a', 'oaccruals_ni', 'taccruals_ni', 'netis_at', 'eqnetis_at', 'dbnetis_at', 'niq_be', 'niq_be_chg1', 'niq_at', 'niq_at_chg1', 'ebit_bev', 'ebit_sale', 'sale_bev', 'at_turnover', 'gp_at', 'gp_atl1', 'ope_be', 'ope_bel1', 'op_at', 'op_atl1', 'cop_at', 'cop_atl1', 'f_score', 'o_score', 'z_score', 'pi_nix', 'at_be', 'saleq_gr1', 'rd_me', 'rd_sale', 'opex_at', 'emp_gr1', 'rd5_at', 'age', 'dsale_dinv', 'dsale_drec', 'dgp_dsale', 'dsale_dsga', 'sale_emp_gr1', 'tangibility', 'kz_index', 'ocfq_saleq_std', 'cash_at', 'ni_ar1', 'ni_ivol', 'earnings_variability', 'aliq_at', 'aliq_mat', 'seas_1_1an', 'seas_1_1na', 'seas_2_5an', 'seas_2_5na', 'seas_6_10an', 'seas_6_10na', 'seas_11_15an', 'seas_11_15na', 'seas_16_20an', 'seas_16_20na', 'market_equity', 'ivol_ff3_21d', 'ivol_capm_252d', 'ivol_capm_21d', 'ivol_hxz4_21d', 'rvol_21d', 'beta_60m', 'betabab_1260d', 'beta_dimson_21d', 'turnover_126d', 'turnover_var_126d', 'dolvol_126d', 'dolvol_var_126d', 'prc', 'ami_126d', 'zero_trades_21d', 'zero_trades_126d', 'zero_trades_252d', 'rmax1_21d', 'rskew_21d', 'iskew_capm_21d', 'iskew_ff3_21d', 'iskew_hxz4_21d', 'coskew_21d', 'ret_1_0', 'betadown_252d', 'bidaskhl_21d', 'ret_3_1', 'ret_9_1', 'ret_12_7', 'corr_1260d', 'rmax5_21d', 'rmax5_rvol_21d', 'ni_be', 'ocf_at', 'ocf_at_chg1', 'mispricing_perf', 'mispricing_mgmt', 'qmj', 'qmj_prof', 'qmj_growth', 'qmj_safety']

class dispersion_factor:
    def __init__(
            self,
            n_groups: int=5,
            n_models: int=50,
            n_features_per_model: int=80,
            rebalance_frep: str="M",
            enable_hyperopt: str="遗传",
            param_grid: dict=None,      
            opt_metric: str="valid_rmse",
            ga_pop_size: int=20,        
            ga_n_generations: int=10,   
            ga_cxpb: float=0.7,         
            ga_mutpb: float=0.2,
            train_window_years: int=6,
                 ):
        #重要参数
        self.n_groups = n_groups
        self.n_models = n_models
        self.n_features_per_model = n_features_per_model
        self.rebalance_frep = rebalance_frep
        self.yearly_models = {}
        self.yearly_feature_sets = {}
        self.enable_hyperopt = enable_hyperopt
        self.default_param_grid = {
            "n_estimators":np.arange(200,2100,200).tolist(),
            'learning_rate': np.arange(0.02,0.06,0.01).tolist(),
            'max_depth': np.arange(2,9,2).tolist(),
            'min_child_samples': np.arange(10,31,10).tolist(),
            'subsample': np.arange(0.7,1.01,0.1).tolist(),
            'colsample_bytree': np.arange(0.5,1.01,0.1).tolist(),
        }
        self.param_grid = param_grid if param_grid is not None else self.default_param_grid
        self.opt_metric = opt_metric
        
        self.ga_pop_size = ga_pop_size
        self.ga_n_generations = ga_n_generations
        self.ga_cxpb = ga_cxpb
        self.ga_mutpb = ga_mutpb
        self.param_index_map = {
            'n_estimators': list(range(len(self.param_grid['n_estimators']))),
            'learning_rate': list(range(len(self.param_grid['learning_rate']))),
            'max_depth': list(range(len(self.param_grid['max_depth']))),
            'min_child_samples': list(range(len(self.param_grid['min_child_samples']))),
            'subsample': list(range(len(self.param_grid['subsample']))),
            'colsample_bytree': list(range(len(self.param_grid['colsample_bytree'])))
        }
        
        self.param_names = list(self.param_index_map.keys())
        self.train_window_years = train_window_years
    
    def optimize_lgb_params(self, X_train, y_train, X_val, y_val, random_state):

            best_score = float('inf')
            best_params = None
            best_model = None
            
            param_combinations = ParameterGrid(self.param_grid)
            
            for params in param_combinations:

                model = lgb.LGBMRegressor(
                    random_state=random_state,
                    verbose=-1,
                    **params
                )
                
                early_stopping = lgb.early_stopping(stopping_rounds=10, verbose=False)
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[early_stopping]
                )
                
                val_pred = model.predict(X_val)
                val_rmse = np.sqrt(sklearn.metrics.mean_squared_error(y_val, val_pred))
                
                if val_rmse < best_score:
                    best_score = val_rmse
                    best_params = params
                    best_model = model
            
            return best_model, best_params
        
    def optimize_lgb_params_ga(self, X_train, y_train, X_val, y_val, random_state):

            def evaluate(individual):

                params = {}
                for i, param_name in enumerate(self.param_names):
                    idx = individual[i]
                    params[param_name] = self.param_grid[param_name][idx]
                
                model = lgb.LGBMRegressor(
                    random_state=random_state,
                    verbose=-1,
                    **params
                )

                early_stopping = lgb.early_stopping(stopping_rounds=10, verbose=False)
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[early_stopping]
                )

                val_pred = model.predict(X_val)
                val_rmse = np.sqrt(sklearn.metrics.mean_squared_error(y_val, val_pred))
                
                return (val_rmse,)
            if not hasattr(creator,"FitnessMin"):
                creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
            if not hasattr(creator,"Individual"):
                creator.create("Individual", list, fitness=creator.FitnessMin)

            toolbox = base.Toolbox()
            
            for i, param_name in enumerate(self.param_names):
                def create_param(idx=i):
                    param_name = self.param_names[idx]
                    return random.choice(self.param_index_map[param_name])
                toolbox.register(f"attr_{param_name}", create_param)
            
            attrs = []
            for param_name in self.param_names:
                attrs.append(getattr(toolbox, f"attr_{param_name}"))
            
            toolbox.register("individual", tools.initCycle, creator.Individual, attrs, n=1)
            toolbox.register("population", tools.initRepeat, list, toolbox.individual)
            

            toolbox.register("mate", tools.cxTwoPoint)
            toolbox.register("mutate", tools.mutUniformInt, 
                            indpb=0.2, 
                            low=[0]*len(self.param_names),
                            up=[len(self.param_grid[p])-1 for p in self.param_names])
            toolbox.register("select", tools.selTournament, tournsize=3)
            toolbox.register("evaluate", evaluate)
            
            pop = toolbox.population(n=self.ga_pop_size)
            
            hof = tools.HallOfFame(1)

            stats = tools.Statistics(lambda ind: ind.fitness.values)
            stats.register("avg", np.mean)
            stats.register("min", np.min)
            stats.register("max", np.max)

            pop, log = algorithms.eaSimple(
                pop, toolbox,
                cxpb=self.ga_cxpb,
                mutpb=self.ga_mutpb,
                ngen=self.ga_n_generations,
                stats=stats,
                halloffame=hof,
                verbose=False
            )
            
            best_individual = hof[0]
            best_params = {}
            for i, param_name in enumerate(self.param_names):
                idx = best_individual[i]
                best_params[param_name] = self.param_grid[param_name][idx]
            best_model = lgb.LGBMRegressor(
                random_state=random_state,
                verbose=-1,
                **best_params
            )
            early_stopping = lgb.early_stopping(stopping_rounds=10, verbose=False)
            best_model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[early_stopping]
            )
            
            return best_model, best_params

    #The first six years of the test_year are grouped separately for training.
    def train_yearly(self,train_data_window,test_year,split_year):
            
        yearly_models = []
        yearly_feature_sets = []
        split_year = pd.Timestamp(f"{split_year}-01-01")
        train_data = train_data_window[train_data_window.index.get_level_values(1) < split_year]
        test_data = train_data_window[train_data_window.index.get_level_values(1) >= split_year]
        for i in range(self.n_models):
            selected_features = np.random.choice(FACTOR_LABES,size=self.n_features_per_model, replace=False)
            yearly_feature_sets.append(selected_features)
            X_train = train_data[selected_features]
            y_train = train_data["ret_exc_lead1m"]
            X_val = test_data[selected_features]
            y_val = test_data["ret_exc_lead1m"]
            if self.enable_hyperopt == "遍历":
                print(f"=====模型 {i+1}/{self.n_models} 正在进行超参数优化=====")
                model, best_params = self.optimize_lgb_params(X_train, y_train, X_val, y_val, random_state=i)
                print(f"模型 {i+1} 最优超参数：{best_params}--遍历算法")
            elif self.enable_hyperopt == "遗传":
                print(f"=====模型 {i+1}/{self.n_models} 正在进行超参数优化=====")
                model, best_params = self.optimize_lgb_params_ga(X_train, y_train, X_val, y_val, random_state=i)
                print(f"模型 {i+1} 最优超参数：{best_params}--遗传算法")
            else:
                model = lgb.LGBMRegressor(random_state=i,
                                        n_estimators=2000,
                                        learning_rate=0.05,
                                        max_depth=3,
                                        min_child_samples=20,
                                        subsample=0.05,
                                        colsample_bytree=0.05,
                                        verbose=-1)
                # model = lgb.LGBMRegressor(random_state=i,
                #                         verbose=-1)
                early_stopping = lgb.early_stopping(stopping_rounds=10,verbose=False)
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)],callbacks=[early_stopping])
            yearly_models.append(model)
        self.yearly_models[test_year] = yearly_models
        self.yearly_feature_sets[test_year] = yearly_feature_sets

    def disperison_factor(
            self,
            data_train: pd.DataFrame,   
            data_test: pd.DataFrame,    
    ):
        data_train = data_train.copy()
        data_test = data_test.copy()
        data_train.index = data_train.index.set_levels(pd.to_datetime(data_train.index.levels[1]), level=1)
        data_test.index = data_test.index.set_levels(pd.to_datetime(data_test.index.levels[1]), level=1)
        test_dates = pd.to_datetime(data_test.index.get_level_values(1))
        test_years = sorted(test_dates.year.unique())
        for test_year in test_years:
            start_year = test_year - self.train_window_years
            split_year = test_year - 2
            
            train_window_mask = (
                (data_train.index.get_level_values(1).year >= start_year) &
                (data_train.index.get_level_values(1).year < test_year)
            )
            train_data_window = data_train[train_window_mask]
            self.train_yearly(train_data_window,test_year,split_year)
        test_predictions = []
        print("=====开始测试=====")
        for test_year in test_years:
            test_year_mask = data_test.index.get_level_values(1).year == test_year
            test_data_year = data_test[test_year_mask]
            yearly_models = self.yearly_models[test_year]
            yearly_feature_sets = self.yearly_feature_sets[test_year]
            
            year_predictions = []
            for i in range(self.n_models):
                selected_features = yearly_feature_sets[i]
                X_test = test_data_year[selected_features]
                model = yearly_models[i]
                y_test_pre = model.predict(X_test)
                year_predictions.append(y_test_pre)
            year_predictions = np.array(year_predictions).T
            test_predictions.extend(year_predictions)
        test_predictions_df = pd.DataFrame(
            test_predictions,
            columns=[f"model_{i}" for i in range(self.n_models)],
            index=data_test.index
        )  
        factor = test_predictions_df.std(axis=1)
        result_factor = data_test.join(
            pd.Series(factor,name="factor",index=factor.index),
            how="inner"
        )
        return result_factor
        
    ##因子处理
    def factor_processing(
            self,
            data: pd.DataFrame
    ):
        ##去极值
        def extreme_value_removal(
                data: pd.DataFrame
        ):
            def mad_outlier_removal(data):
                median = data.median()
                mad = np.median(np.abs(data-median))
                if mad == 0:
                    return data
                upper = median + 3*1.4826*mad
                lower = median - 3*1.4826*mad
                return data.clip(lower,upper)
            def rank_nomalization(data):
                rank = data.rank(ascending=True,method="average")
                return 2*(rank-rank.min())/(rank.max() - rank.min())-1
            data["factor"] = mad_outlier_removal(data["factor"])
            data["factor"] = rank_nomalization(data["factor"])
            return data
        
        #中性化
        def neutralization_indusry_market(
                data,
                eps: float = 1e-8
            ):
            industry_dummies = pd.get_dummies(data["ff49"], prefix="Dummy", drop_first=False).astype(int)
            X = pd.concat([np.log(data["me"]), industry_dummies], axis=1)
            X_mat = X.values
            y = data["factor"].values.reshape(-1, 1)
            XT = X_mat.T
            XTX = XT @ X_mat
            XTX_reg = XTX + eps * np.eye(XTX.shape[0])
            beta = inv(XTX_reg) @ XT @ y
            y_hat = X_mat @ beta
            neutralized_factor = (y - y_hat).flatten()
            data["factor"] = neutralized_factor
            return data
        
        ##标准化
        def stand_func(
                data: pd.DataFrame
            ):
            factor_mean = data["factor"].mean()
            factor_std = data["factor"].std()
            data["factor"] = np.where(factor_std>1e-8,(data["factor"]-factor_mean)/factor_std,0)
            return data
        
        for month in data.index.get_level_values(1).unique():
            month_mask = data.index.get_level_values(1) == month
            month_data = data.loc[month_mask].copy()
            #month_data = extreme_value_removal(month_data)
            month_data = neutralization_indusry_market(month_data)
            month_data = stand_func(month_data)
            data.loc[month_mask,"factor"] = month_data["factor"]

        return data
    
    ##因子 IC 系列指标
    def calculate_factor_metrics(
            self, 
            data: pd.DataFrame,
            group=True
    ):
        if group:
            q_labels=["Q1","Q2","Q3","Q4","Q5"]
            rankic_dict = {label:[] for label in q_labels}

            dates = pd.Series(data.index.get_level_values(1)).unique()
            for i in range(len(dates)-1):
                curr_date = dates[i]
                factor = data[data.index.get_level_values(1) == curr_date][['factor',"ret_exc_lead1m"]].dropna()
                factor["label"] = pd.qcut(factor["factor"],q=5,labels=q_labels)
                for label in q_labels:
                    factor_bin = factor[factor["label"]==label]
                    if len(factor_bin) < 30:
                        continue
                    rankic = stats.spearmanr(factor_bin['factor'],factor_bin["ret_exc_lead1m"])[0]
                    rankic_dict[label].append(rankic)
            for label in q_labels:
                rankic_series = pd.Series(rankic_dict[label])
            # 输出
                print(f"===={label}====")
                print(f"RankIC均值: {rankic_series.mean():.2%}")
                print(f"RankIC标准差: {rankic_series.std():.2%}")
                print(f"IC-IR: {rankic_series.mean() / rankic_series.std():.2f}")
                print(f"IC>0占比: {len(rankic_series[rankic_series>0])/len(rankic_series):.2%}")
        else:
            rankic_series = []
            dates = pd.Series(data.index.get_level_values(1)).unique()#获取时间
            for i in range(len(dates)-1):
                curr_date = dates[i]
                factor = data[data.index.get_level_values(1) == curr_date][['factor',"ret_exc_lead1m"]].dropna()#分歧度及下期收益
                if len(factor) < 30:
                    continue
                rankic = stats.spearmanr(factor['factor'],factor["ret_exc_lead1m"])[0]
                rankic_series.append(rankic)
            rankic_series = pd.Series(rankic_series)
            # 输出
            print("====结果====")
            print(f"RankIC均值: {rankic_series.mean():.2%}")
            print(f"RankIC标准差: {rankic_series.std():.2%}")
            print(f"IC-IR: {rankic_series.mean() / rankic_series.std():.2f}")
            print(f"IC>0占比: {len(rankic_series[rankic_series>0])/len(rankic_series):.2%}")

    ##因子分组
    def factor_group(
            self,
            data: pd.DataFrame,
            weight_type: str,
            ):
        data.index = data.index.set_levels([
                        data.index.levels[0],
                        pd.to_datetime(data.index.levels[1]),
                        ])
        data = data.sort_index(level=[1,0])

        ##调仓周期
        rebalance_date = pd.Series(data.index.get_level_values(1)).dt.to_period(self.rebalance_frep).unique()
        rebalance_date = [pd.Period(p).end_time.normalize() for p in rebalance_date]
        rebalance_date = [m for m in rebalance_date if m in pd.Series(data.index.get_level_values(1)).values]
        
        ##周期收益
        group_returns = []
        group_weights = {}
        group_turnovers = []
        for i in range(len(rebalance_date)):
            current_reblance_date = rebalance_date[i]
            factor_current = data.loc[(slice(None),current_reblance_date),["factor","me","ret_exc_lead1m"]]
            if len(factor_current) < self.n_groups:
                continue
            #因子分组
            factor_current["group"] = pd.qcut(
                factor_current["factor"],
                q=self.n_groups,
                labels=[f"Group{i+1}" for i in range(self.n_groups)],
                duplicates="drop"
            )
            factor_current["group"] = factor_current["group"].astype(str)
            
            ##计算权重
            current_group_weights = self.calculate_weight(factor_current,weight_type=weight_type)
            group_weights[current_reblance_date] = current_group_weights

            if i >= 1:
                prev_reblance_date = rebalance_date[i-1]
                prev_group_weights = group_weights.get(prev_reblance_date,{})
                period_turnovers = self.calculate_turnover_rate(
                    current_group_weights,
                    prev_group_weights,
                    current_reblance_date
                )
                group_turnovers.append(period_turnovers)

            period_stock_return = data.loc[(slice(None),current_reblance_date),["factor","ret_exc_lead1m","me"]]
            period_data = pd.merge(period_stock_return,factor_current["group"],left_index=True,right_index=True,how="inner")
            if not period_data.empty:
                if weight_type == "E":
                    period_group_return = period_data.groupby(["group"]).apply(lambda x: x["ret_exc_lead1m"].mean()).reset_index(name="return_month_mean")
                elif weight_type == "M":
                    period_group_return = period_data.groupby(["group"]).apply(self.weight_return).reset_index(name="return_month_mean")
            else:
                continue
            period_group_return["eom"] = current_reblance_date
            group_returns.append(period_group_return)
        group_returns = pd.concat(group_returns,ignore_index=True)
        group_returns_wide = group_returns.pivot(index="eom", columns="group", values="return_month_mean")

        if group_turnovers:
            group_turnovers_df = pd.concat(group_turnovers,ignore_index=True)
            group_turnovers_wide = group_turnovers_df.pivot(index="eom",columns="group",values="turnover")
            for col in group_turnovers_wide.columns:
                group_returns_wide[f"{col}_turnover"] = group_turnovers_wide[col]
                
        results = {}
        for group in [f"Group{i+1}" for i in range(self.n_groups)]:
            strat_ret = group_returns_wide[group].dropna()
            # 计算年化超额收益
            excess_annual = self.calculate_excess_return(strat_ret.values)

            ##计算信息比率
            ir = self.calculate_IR(strat_ret.values)

            ##胜率
            win_rate = self.calculate_win_rate(strat_ret.values)

            #换手率
            turnover_col = f"{group}_turnover"
            if turnover_col in group_returns_wide.columns:
                turnover_series = group_returns_wide[turnover_col].dropna()
                avg_turnover = turnover_series.mean()
                annual_turnover = avg_turnover * 12 
            else:
                avg_turnover = np.nan
                annual_turnover = np.nan

            results[group] = {
                "年化超额收益率(%)": excess_annual * 100,
                "信息比率":ir,
                "胜率":win_rate,
                "换手率":round(annual_turnover*100,2)
            }
        return pd.DataFrame(results).T, group_returns_wide

    ##年化超额收益率
    def calculate_excess_return(
            self,
            strategy_return: pd.DataFrame,
        ):
        strategy_return = pd.Series(strategy_return)
        strategy_cum = (1+strategy_return).prod()-1
        annual_factor = 12
        n_periods = len(strategy_return)
        strategy_annual = (1+strategy_cum)**(annual_factor/n_periods)-1
        excess_annual = strategy_annual
        return round(excess_annual, 4)

    ##信息比率
    def calculate_IR(
            self,
            strategy_return: pd.DataFrame,
        ):
        strategy_return = pd.Series(strategy_return)

        excess_return = strategy_return
        mean_excess = excess_return.mean()
        tracking_error = excess_return.std()

        ir = mean_excess / tracking_error

        return ir

    ##组合胜率
    def calculate_win_rate(
            self,
            strategy_return: pd.DataFrame,     
        ):
        total_periods = len(strategy_return)
        if total_periods == 0:
            return np.nan
        win_periods = (strategy_return > 0).sum()

        return win_periods / total_periods

    ##换手率
    def calculate_turnover_rate(
            self,
            current_weights: pd.DataFrame,
            prev_weights: pd.DataFrame,
            current_date: pd.DataFrame
        ):
        turnover_list = []
        for group in current_weights.keys():
            current_stock_weights = current_weights.get(group,{})
            prev_stock_weights = prev_weights.get(group, {})

            all_stock = set(current_stock_weights.keys()).union(set(prev_stock_weights.keys()))
            total_change = 0

            for stock_id in all_stock:
                current_w = current_stock_weights.get(stock_id,0)
                prev_w = prev_stock_weights.get(stock_id,0)
                total_change += abs(current_w - prev_w)

            turnover_list.append({
                "eom":current_date,
                "group":group,
                "turnover":total_change/2
            })
        return pd.DataFrame(turnover_list)

    ##权重
    def calculate_weight(
            self,
            factor_df: pd.DataFrame,
            weight_type: str
            ):
        group_weights = {}
        groups = factor_df["group"].unique()
        if weight_type == "E":
            for group in groups:
                group_stocks = factor_df[factor_df["group"] == group].index.get_level_values(0).tolist()
                stock_weight = 1 / len(group_stocks)
                group_weights[group] = {stock:stock_weight for stock in group_stocks}
            return group_weights  
        elif weight_type == "M":
            for group in groups:
                group_stocks = factor_df[factor_df["group"] == group]
                group_stocks = group_stocks[group_stocks["me"]>0]
                if len(group_stocks) == 0:
                    group_weights[group] = {}
                    continue
                total_cap = group_stocks["me"].sum()
                group_stocks["weight"] = group_stocks["me"]/ total_cap
                group_weight = group_stocks.set_index(group_stocks.index.get_level_values(0))["weight"].to_dict()
                group_weights[group] = group_weight
            return group_weights

    ##市值加权收益率
    def weight_return(
            self,
            data: pd.DataFrame
    ):
        returns = data["ret_exc_lead1m"]
        capitals = data["me"]
        total_cap = capitals.sum()
        if total_cap == 0:
            return 0
        return (returns*capitals).sum()/total_cap


if __name__ == "__main__":
    log_file = open('./model/disperison_factor/run.log', 'w', encoding='utf-8')
    sys.stdout = log_file
    data = pd.read_csv("./data/CHN_stand.csv")
    data = data.set_index(["id", "eom"])
    ##测试集
    data_test = data[data.index.get_level_values(1)>="2017-01-01"]  
    ##训练集
    data_train = data[data.index.get_level_values(1)<"2017-01-01"]

    d = dispersion_factor(n_models=100,n_features_per_model=72,enable_hyperopt="NO")

    data_reslut = d.disperison_factor(data,data_test)
    data_reslut
    data_processing = data_reslut
    print("===========因子处理前==========")
    d.calculate_factor_metrics(data_processing,group=False)
    data_processing = d.factor_processing(data_reslut)
    print("===========因子处理后==========")
    d.calculate_factor_metrics(data_processing,group=False)
    data_processing = d.factor_processing(data_reslut)
    data_processing.to_csv("./data/CHN_factor_dispersion.csv")
    result1,result2 = d.factor_group(data_processing,weight_type="M")        
    print(result1)
    sys.stdout = sys.__stdout__
    log_file.close()

