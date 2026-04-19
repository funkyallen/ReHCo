import os
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer


def preprocess_data(X_lbl, X_unl, *X_targets, cat_threshold=10):
    """
    Preprocesses data for NN and Tree-based models without data leakage.
    Uses ColumnTransformer for robust and scalable feature engineering.
    """
    # 1. 缁熶竴杞崲涓?DataFrame 浠ヤ究鍩轰簬鍒楀悕鎿嶄綔
    if not isinstance(X_lbl, pd.DataFrame):
        X_lbl = pd.DataFrame(X_lbl)
    X_unl = pd.DataFrame(X_unl, columns=X_lbl.columns) if not isinstance(X_unl, pd.DataFrame) else X_unl.copy()
    processed_targets = []
    for X_target in X_targets:
        if not isinstance(X_target, pd.DataFrame):
            processed_targets.append(pd.DataFrame(X_target, columns=X_lbl.columns))
        else:
            processed_targets.append(X_target.copy())
    
    # 纭繚绫诲埆鍒楀湪鎷熷悎鍓嶇粺涓€杞崲涓哄瓧绗︿覆锛岄伩鍏?SimpleImputer(fill_value='Missing') 鍦ㄦ暟鍊煎垪涓婃姤閿?
    # 鎴戜滑鍏堝湪澶囦唤涓婃搷浣?
    X_lbl = X_lbl.copy()
    X_unl = X_unl.copy()
    processed_targets = [target.copy() for target in processed_targets]
    
    # 鎷兼帴璁粌闆嗙敤浜庢嫙鍚堢粺璁￠噺 (闃叉鐗瑰緛娉勯湶)
    X_train = pd.concat([X_lbl, X_unl], axis=0, ignore_index=True)

    # 2. 鍓旈櫎甯告暟鍒?(Constant Features)
    constant_cols = [col for col in X_train.columns if X_train[col].nunique(dropna=True) <= 1]
    if constant_cols:
        X_train.drop(columns=constant_cols, inplace=True)
        X_lbl.drop(columns=constant_cols, inplace=True)
        X_unl.drop(columns=constant_cols, inplace=True)
        for target in processed_targets:
            target.drop(columns=constant_cols, inplace=True)

    # 3. 鐗瑰緛鍒嗙被鎺ㄦ柇閫昏緫 (Feature Typing)
    obj_cols = set(X_train.select_dtypes(include=['object', 'category', 'bool']).columns)
    int_cols = X_train.select_dtypes(include=['int64', 'int32', 'int16', 'int8', 'uint64', 'uint32', 'uint16', 'uint8']).columns
    
    # 灏?unique 鍊艰緝灏戠殑鏁存暟鍒椾篃瑙嗕负绫诲埆鐗瑰緛
    for col in int_cols:
        if X_train[col].nunique(dropna=True) <= cat_threshold:
            obj_cols.add(col)

    cat_cols = list(obj_cols)
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    # 閲嶈锛氬皢鎵€鏈夋帹鏂嚭鐨勭被鍒垪杞崲涓哄瓧绗︿覆绫诲瀷锛屽惁鍒?SimpleImputer 鐨?'Missing' 濉厖浼氭姤閿?
    for col in cat_cols:
        X_lbl[col] = X_lbl[col].astype(str)
        X_unl[col] = X_unl[col].astype(str)
        for target in processed_targets:
            target[col] = target[col].astype(str)
    
    # 鏇存柊 X_train 浠ヤ究鎷熷悎
    X_train = pd.concat([X_lbl, X_unl], axis=0, ignore_index=True)

    # 杩涗竴姝ュ尯鍒嗕綆鍩烘暟(Low Cardinality)鍜岄珮鍩烘暟(High Cardinality)绫诲埆鐗瑰緛
    low_card_cats = [col for col in cat_cols if X_train[col].nunique(dropna=True) <= cat_threshold]
    high_card_cats = [col for col in cat_cols if col not in low_card_cats]

    # 4. 鏋勫缓 sklearn Pipelines (鏍稿績閫昏緫)
    
    # 鏁板€煎瀷锛氫腑浣嶆暟濉厖 -> 鏍囧噯鍖?
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # 浣庡熀鏁扮被鍒細甯搁噺濉厖 -> One-Hot 缂栫爜
    # sparse_output=False 纭繚杈撳嚭瀵嗛泦鐭╅樀锛岄€傞厤 NN
    cat_low_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # 楂樺熀鏁扮被鍒細甯搁噺濉厖 -> Ordinal 缂栫爜
    # 娉ㄦ剰锛氳繖閲岀紪鐮佸悗杈撳嚭鐨勬槸鏁存暟绱㈠紩锛屼笉鍐嶇粡杩?StandardScaler锛?
    cat_high_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
        ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    # 5. 缁勫悎 ColumnTransformer
    transformers = []
    if num_cols:
        transformers.append(('num', num_pipeline, num_cols))
    if low_card_cats:
        transformers.append(('cat_low', cat_low_pipeline, low_card_cats))
    if high_card_cats:
        transformers.append(('cat_high', cat_high_pipeline, high_card_cats))

    preprocessor = ColumnTransformer(transformers=transformers, remainder='drop', n_jobs=None)

    # 6. 鎷熷悎涓庤浆鎹?(Fit on Train, Transform on All)
    preprocessor.fit(X_train)
    
    X_lbl_out = preprocessor.transform(X_lbl)
    X_unl_out = preprocessor.transform(X_unl)
    target_outputs = [preprocessor.transform(target) for target in processed_targets]

    return (X_lbl_out, X_unl_out, *target_outputs)


def load_data(path):
    """
    Loads data from a CSV file.
    
    Args:
        path (str): Path to the CSV file.
        
    Returns:
        X (pd.DataFrame): Features.
        y (np.array): Target.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found at {path}")
    
    try:
        df = pd.read_csv(path)
    except:
        df = pd.read_csv(path, header=None)

    target_col = df.columns[-1]
    X = df.drop(columns=[target_col])
    y = df[target_col].values

    # Ensure y is numeric
    if not np.issubdtype(y.dtype, np.number):
        le = LabelEncoder()
        y = le.fit_transform(y)
        y = y.astype(float)
        
    return X, y



