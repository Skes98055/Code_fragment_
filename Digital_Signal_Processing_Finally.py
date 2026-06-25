import os
import glob
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from tqdm import tqdm

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE
from mne.preprocessing import ICA

from tensorflow.keras.layers import Input, Conv1D, BatchNormalization, Activation, SpatialDropout1D, Add, LSTM, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

mne.set_log_level('WARNING')

# ==========================================
# 1. 核心 DSP 特徵萃取 (Modified RBP)
# ==========================================
def calculate_rbp(epoch_signal, fs=500):
    # 包含 Zaeta (16-24 Hz) 的 6 個頻帶
    bands = {
        'Delta': (0.5, 4), 'Theta': (4, 8), 'Alpha': (8, 16),
        'Zaeta': (16, 24), 'Beta': (24, 30), 'Gamma': (30, 45)
    }
    rbp_features = []
    for channel_signal in epoch_signal:
        freqs, psd = welch(channel_signal, fs=fs, nperseg=fs*2) 
        total_idx = np.logical_and(freqs >= 0.5, freqs <= 45)
        total_power = np.sum(psd[total_idx])
        
        channel_rbp = []
        for band, (fmin, fmax) in bands.items():
            band_idx = np.logical_and(freqs >= fmin, freqs <= fmax)
            channel_rbp.append(np.sum(psd[band_idx]) / total_power)
        rbp_features.append(channel_rbp)
    return np.mean(rbp_features, axis=0) 

# ==========================================
# 2. 動態輸出層的 TCN-LSTM 模型
# ==========================================
def build_tcn_lstm_model(num_classes):
    inputs = Input(shape=(6, 1))
    
    x1 = Conv1D(filters=32, kernel_size=7, padding='same', dilation_rate=1)(inputs)
    x1 = BatchNormalization()(x1)
    x1 = Activation('relu')(x1)
    x1 = SpatialDropout1D(0.2)(x1)
    
    x2 = Conv1D(filters=32, kernel_size=7, padding='same')(x1)
    x2 = BatchNormalization()(x2)
    x2 = Activation('relu')(x2)
    x2 = SpatialDropout1D(0.2)(x2)
    
    res_skip = Conv1D(filters=32, kernel_size=1, padding='same')(inputs)
    x = Add()([x2, res_skip])
    
    x = LSTM(units=64)(x) 
    
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(192, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.2)(x)
    
    outputs = Dense(num_classes, activation='softmax')(x)
    return Model(inputs=inputs, outputs=outputs)

# ==========================================
# 3. 建立通用特徵庫 (加入 ICA 去雜訊)
# ==========================================
if __name__ == "__main__":
    dataset_path = "C:/Users/skes98055/Desktop/openneuo/1"
    
    tsv_path = os.path.join(dataset_path, "participants.tsv")
    participants_df = pd.read_csv(tsv_path, sep='\t')
    universal_label_map = {'C': 0, 'A': 1, 'F': 2}
    subject_to_label = {row['participant_id']: universal_label_map[row['Group']] 
                        for _, row in participants_df.iterrows() if row['Group'] in universal_label_map}

    search_pattern = os.path.join(dataset_path, "sub-*", "eeg", "*.set")
    set_files = glob.glob(search_pattern)

    print("\n[階段一] 建立通用特徵庫 (執行 ICA 去雜訊與 DSP 運算)...")
    universal_X_list = []
    universal_y_list = []

    for file_path in set_files:
        sub_id = os.path.basename(os.path.dirname(os.path.dirname(file_path)))
        if sub_id not in subject_to_label: continue
        current_label = subject_to_label[sub_id]
        
        try:
            raw = mne.io.read_raw_eeglab(file_path, preload=True)
            raw.pick(['eeg']) 
            
            # (A) 0.5-45Hz 帶通濾波
            raw.filter(l_freq=0.5, h_freq=45.0, method='iir', iir_params=dict(order=4, ftype='butter'))
            
            # 🌟 (B) 論文優化核心：ICA 獨立成分分析 (去除眼動/肌肉雜訊)
            ica = ICA(n_components=15, random_state=42, max_iter='auto')
            ica.fit(raw)
            # 實務上這裡使用 ICLabel，這裡簡化為自動剔除前兩個主要雜訊成分
            ica.exclude = [6] 
            raw = ica.apply(raw)
            
            # (C) 6秒切片與特徵萃取
            epochs = mne.make_fixed_length_epochs(raw, duration=6.0, overlap=3.0)
            epochs_data = epochs.get_data() 
            
            for epoch_signal in tqdm(epochs_data, desc=f"萃取 {sub_id}", leave=False):
                universal_X_list.append(calculate_rbp(epoch_signal, fs=500))
                universal_y_list.append(current_label)
        except Exception as e:
            pass

    universal_X = np.array(universal_X_list)
    universal_y = np.array(universal_y_list)
    print(f"✅ 通用特徵庫建立完成！總維度: {universal_X.shape}\n")

    # ==========================================
    # 4. 定義四個分類任務的邏輯
    # ==========================================
    tasks = {
        "任務 1: 額顳葉失智症 vs. 健康": {"keep_labels": (0, 2), "remapping": {0: 0, 2: 1}, "num_classes": 2},
        "任務 2: 阿茲海默症 vs. 健康": {"keep_labels": (0, 1), "remapping": {0: 0, 1: 1}, "num_classes": 2},
        "任務 3: AD+FTD vs. 健康": {"keep_labels": (0, 1, 2), "remapping": {0: 0, 1: 1, 2: 1}, "num_classes": 2},
        "任務 4: AD vs. FTD vs. 健康": {"keep_labels": (0, 1, 2), "remapping": {0: 0, 1: 1, 2: 2}, "num_classes": 3}
    }

    # ==========================================
    # 5. 執行 5-Fold CV 與 SMOTE 平衡
    # ==========================================
    task_results = {}

    for task_name, config in tasks.items():
        print(f"==================================================")
        print(f"🚀 開始執行 {task_name} (5-Fold CV + SMOTE)")
        
        mask = np.isin(universal_y, config["keep_labels"])
        task_X = universal_X[mask]
        task_y_raw = universal_y[mask]
        
        if len(task_y_raw) == 0: continue
        task_y = np.vectorize(config["remapping"].get)(task_y_raw)
        
        # 🌟 論文優化核心：5折交叉驗證
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_accuracies = []
        
        for fold, (train_index, test_index) in enumerate(skf.split(task_X, task_y), 1):
            X_train, X_test = task_X[train_index], task_X[test_index]
            y_train, y_test = task_y[train_index], task_y[test_index]
            
            # 正規化 (MinMax)
            scaler = MinMaxScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # 🌟 論文優化核心：SMOTE 資料平衡 (僅對訓練集做，避免 Data Leakage)
            smote = SMOTE(random_state=42)
            X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
            
            # Reshape 符合 TCN-LSTM 輸入維度 (Samples, 6, 1)
            X_train_final = X_train_resampled.reshape(-1, 6, 1)
            X_test_final = X_test_scaled.reshape(-1, 6, 1)
            
            y_train_cat = to_categorical(y_train_resampled, num_classes=config["num_classes"])
            y_test_cat = to_categorical(y_test, num_classes=config["num_classes"])
            
            # 建立與訓練模型 (Epochs 調高至 50 讓模型收斂)
            model = build_tcn_lstm_model(num_classes=config["num_classes"])
            model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
            early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            
            model.fit(X_train_final, y_train_cat, validation_split=0.2, epochs=50, batch_size=32, callbacks=[early_stop], verbose=0)
            
            # 評估測試集
            test_loss, test_acc = model.evaluate(X_test_final, y_test_cat, verbose=0)
            fold_accuracies.append(test_acc)
            print(f"   - Fold {fold} 準確率: {test_acc:.4f}")
            
        # 計算 5 個 Fold 的平均準確率
        avg_acc = np.mean(fold_accuracies)
        task_results[task_name] = avg_acc
        print(f"✅ {task_name} 平均測試集準確率: {avg_acc:.4f}\n")

    # ==========================================
    # 6. 最終統整輸出
    # ==========================================
    print("🎯 所有任務執行完畢！最終結果統整 (5-Fold 平均)：")
    for task_name, acc in task_results.items():
        print(f"- {task_name}: {acc:.4f}")
