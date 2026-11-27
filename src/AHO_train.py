import os
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from util.RegressMetrics import r2_score, mse_score, mae_score, rmse_score, r_score, spearmanr_score
from util.train_tools import build_model, search_params, split_data, load_data
from config.ml_train import init_config_from_train_toml
from config.ml_hyper import init_config_from_hyper_toml
from config.constants import normalize_target, target_column
from util.RegressMetrics import print_metric

import argparse
import json
from argparse import Namespace

from joblib import dump

from rich.status import Status
from rich import print as rp
from dataclasses import asdict
import warnings
warnings.filterwarnings("ignore")

def Parm() -> Namespace:
    """
    cli 参数
    """
    parser = argparse.ArgumentParser(description="AAReact: Atropic Acid Enantioselectivity Prediction")
    parser.add_argument("--task", type=str, help="Indicate whether the task is `hyperparameter tuning`[hyper] or pure `model training`[train].")
    parser.add_argument("--model_config", type=str, help="Model training config file in TOML format.")
    parser.add_argument("--verbose",type=bool, default = False, help="Enable detailed output: True / False")
    args = parser.parse_args()
    return args


def require_training_batch(data_x_path: str) -> None:
    import pickle
    import numpy as np
    path = Path(data_x_path.replace("_data_x.npy", "_data_batch.pkl"))
    if not path.exists():
        raise ValueError(f"Missing training batch metadata: {path}")
    values = np.asarray(pickle.loads(path.read_bytes()), dtype=float)
    if not values.size or not np.all(values == 0):
        raise ValueError(f"Training/hyper search requires BATCH=0 only: {path}")


def main() -> None:
    
    myp = Parm()
    if myp.task == "train":
        with Status("Train model...", spinner = "pong") as status:
            # init config

            config_fp = myp.model_config
            trian_config = init_config_from_train_toml(config_fp) 
            target = normalize_target(trian_config.Train.target)
            require_training_batch(trian_config.Train.data_x)

            # split data
            data_x, data_y, x_label, data_class = load_data(
                trian_config.Train.data_x, 
                trian_config.Train.data_y, 
                trian_config.Train.x_label, 
                trian_config.Train.data_class
            )
            #print("Debug[iaw]:> data_x.shape = {}, data_y.shape = {}, len(x_label) = {}, len(data_class) = {}".format(
            #    data_x.shape, data_y.shape, len(x_label), len(data_class)
            #))
            X_train, X_test, y_train, y_test, class_train, class_test = split_data(data_s = (data_x, data_y, data_class)
                       , seed = trian_config.Train.seed
                       , test_size = trian_config.Train.test_size)

            # train model
            #print("Debug[iaw]:> trian_config.Model: {}".format(asdict(trian_config.Model)))
            model = build_model(trian_config.Model_type, trian_config.Train.seed, trian_config.Train.n_cpu)
            model.set_params(**asdict(trian_config.Model))
            model.fit(X_train, y_train)

        # assessment
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        train_r2 = r2_score(y_pred=train_pred, y_true=y_train)
        test_r2 = r2_score(y_pred=test_pred, y_true=y_test)
        train_r = r_score(y_pred=train_pred, y_true=y_train)
        test_r = r_score(y_pred=test_pred, y_true=y_test)
        train_spearmanr = spearmanr_score(y_pred=train_pred, y_true=y_train)
        test_spearmanr = spearmanr_score(y_pred=test_pred, y_true=y_test)
        train_mse = mse_score(y_pred=train_pred, y_true=y_train)
        test_mse = mse_score(y_pred=test_pred, y_true=y_test)
        train_mae = mae_score(y_pred=train_pred, y_true=y_train)
        test_mae = mae_score(y_pred=test_pred, y_true=y_test)
        train_rmse = rmse_score(y_pred=train_pred, y_true=y_train)
        test_rmse = rmse_score(y_pred=test_pred, y_true=y_test)
        print_metric(["R2", "R", "Spearmanr", "MSE", "MAE", "RMSE"]
                     , [  (train_r2, 0, test_r2)
                        , (train_r, 0, test_r)
                        , (train_spearmanr, 0, test_spearmanr)
                        , (train_mse, 0, test_mse)
                        , (train_mae, 0, test_mae)
                        , (train_rmse, 0, test_rmse)])
        if myp.verbose == True:
            # R2[train, test], R[train, test], Spearmanr[train, test], MSE[train, test], MAE[train, test], RMSE[train, test]
            print("Info[iaw]:> Result, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}".format(train_r2, test_r2
                                                                                      , train_r, test_r
                                                                                      , train_spearmanr, test_spearmanr
                                                                                      , train_mse, test_mse
                                                                                      , train_mae, test_mae
                                                                                      , train_rmse, test_rmse))
        # save 
        rp("Info\\[iaw]:> The model will be saved as `{}`".format(trian_config.Train.model_save))
        model.aa_target = target
        model.aa_target_column = target_column(target)
        model.aa_x_label = x_label
        Path(trian_config.Train.model_save).parent.mkdir(parents=True, exist_ok=True)
        dump(model, trian_config.Train.model_save)
    elif myp.task == "hyper":
        config_fp = myp.model_config
        hyper_config = init_config_from_hyper_toml(config_fp) 
        target = normalize_target(hyper_config.Hyper.target)
        require_training_batch(hyper_config.Hyper.data_x)
        print("Info[iaw]:> Start hyper model: {}, target: {}, search: {}".format(
            hyper_config.Model_type, target, hyper_config.Search.method
        ))
        with Status("Hyper model...", spinner = "pong") as status:
            # split data
            data_x, data_y, x_label, data_class = load_data(
                hyper_config.Hyper.data_x, 
                hyper_config.Hyper.data_y, 
                hyper_config.Hyper.x_label, 
                hyper_config.Hyper.data_class
            )
            #print("Debug[iaw]:> data_x.shape = {}, data_y.shape = {}, len(x_label) = {}, len(data_class) = {}".format(
            #    data_x.shape, data_y.shape, len(x_label), len(data_class)
            #))
            X_train, X_test, y_train, y_test, class_train, class_test = split_data(data_s = (data_x, data_y, data_class)
                       , seed = hyper_config.Hyper.seed
                       , test_size = hyper_config.Hyper.test_size)
            best_params, search_summary = search_params(
                space_file = hyper_config.Search.space_file or None,
                model_name = hyper_config.Model_type, 
                X_train = X_train, 
                y_train = y_train,
                seed = hyper_config.Hyper.seed, 
                n_cpu_opt = hyper_config.Hyper.n_cpu, 
                n_cpu_model = hyper_config.n_cpu,
                cv = hyper_config.Search.cv,
                method = hyper_config.Search.method,
                metric = hyper_config.Search.metric,
                shuffle_cv = hyper_config.Search.shuffle_cv,
                n_trials = hyper_config.Search.n_trials,
                n_startup_trials = hyper_config.Search.n_startup_trials,
                objective_std_penalty = hyper_config.Search.objective_std_penalty,
                train_gap_penalty = hyper_config.Search.train_gap_penalty,
                study_dir = hyper_config.Search.study_dir if hyper_config.Search.study_dir else None,
                )
            print("Info[iaw]>: {} best params: {}".format(hyper_config.Model_type, best_params))
            # best model
            save_model = build_model(hyper_config.Model_type, hyper_config.Hyper.seed, hyper_config.n_cpu)
            save_model.set_params(**best_params)
            save_model.fit(X_train, y_train)
            train_pred = save_model.predict(X_train)
            test_pred = save_model.predict(X_test)
            # metrics
            Path(hyper_config.params_save).parent.mkdir(parents=True, exist_ok=True)
            with open(hyper_config.params_save, "w+") as F:
                F.writelines("SearchMethod: {}\n".format(hyper_config.Search.method))
                F.writelines("BestParams:\n")
                for k, v in best_params.items():
                    F.writelines("{}: {}\n".format(k, v))
                F.writelines("Metric, TrainSet, TestSet\n")
                F.writelines("R2, {:.4F}, {:.4F}\n".format(
                    r2_score(y_pred=train_pred, y_true=y_train), r2_score(y_pred=test_pred, y_true=y_test)
                ))
                F.writelines("MSE, {:.4F}, {:.4F}\n".format(
                    mse_score(y_pred=train_pred, y_true=y_train), mse_score(y_pred=test_pred, y_true=y_test)
                ))
                F.writelines("MAE, {:.4F}, {:.4F}\n".format(
                    mae_score(y_pred=train_pred, y_true=y_train), mae_score(y_pred=test_pred, y_true=y_test)
                ))
                F.writelines("RMSE, {:.4F}, {:.4F}\n".format(
                    rmse_score(y_pred=train_pred, y_true=y_train), rmse_score(y_pred=test_pred, y_true=y_test)
                ))
                F.writelines("Target, {}\n".format(target))
                F.writelines("SearchSummary, {}\n".format(json.dumps(search_summary, sort_keys=True)))
    else:
        print("Error\\[iaw]:> The task is `hyperparameter tuning`[hyper] or pure `model training`[train]!")
        

if __name__ == "__main__":
    main()
