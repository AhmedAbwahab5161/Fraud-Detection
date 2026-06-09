from sklearn.pipeline import Pipeline
import numpy as np
from sklearn.compose import ColumnTransformer 
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, FunctionTransformer , TargetEncoder
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier 
from typing import Dict

def cast_to_string(x):
    return x.astype(str)

def get_preprocessing_pipeline(config : Dict) -> Pipeline:
    median_log_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, validate=False)),
        ("scaler", StandardScaler()),
    ]) 

    ng999_pipeline = Pipeline(steps= [("imputer", SimpleImputer(strategy="median"))])

    to_str_transformer = FunctionTransformer(cast_to_string, validate=False)
    pipeline_9999 = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=9999)),
            ("to_str", to_str_transformer),
            ("target_encode", TargetEncoder(smooth="auto", cv=5)),
        ]
    )

    ohe_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    mode_scale_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("scaler", StandardScaler()),
        ]
    )

    
    addr_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("target_encode", TargetEncoder(smooth="auto", cv=5)),
        ]
    )
    
    m_tf_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(categories=[["F", "T"]] * len(config["model"]["m_tf_cols"])),
            ),
        ]
    )
    
    m4_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(categories=[["M0", "M1", "M2"]])),
        ]
    )
    preprocessor = ColumnTransformer(
    transformers=[
        ("median_log", median_log_pipeline, config["model"]["columns_impute_median"]),
        ("ng999", ng999_pipeline, config["model"]["columns_impute_ng999"]),
        ("9999_target", pipeline_9999, config["model"]["columns_impute_9999"]),
        ("ohe", ohe_pipeline, config["model"]["cols_mode_and_ohe"]),
        ("mode_scale", mode_scale_pipeline, config["model"]["mode_cols_impute"]),
        ("addr1_target", addr_pipeline, config["model"]["addr_cols"]),
        ("m_tf_processing", m_tf_pipeline, config["model"]["m_tf_cols"]),
        ("m4_processing", m4_pipeline, config["model"]["m4_col"]), 
    ],
    remainder="passthrough",) 
    return preprocessor 

def full_pipeline(config : Dict) -> Pipeline: 
    
    preprocessor = get_preprocessing_pipeline(config)
    model = LGBMClassifier(**config["model"]["parameters"])

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('lgb', model)
    ])

    return pipeline
