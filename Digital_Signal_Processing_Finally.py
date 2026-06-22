import os
import glob
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from tqdm import tqdm
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Input, Conv1D, BatchNormalization, Activation, SpatialDropout1D, Add, LSTM, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# 隱藏 MNE 的冗長輸出，讓終端機畫面保持乾淨
mne.set_log_level('WARNING')

# ==========================================
# 步驟 1: 核心 DSP 方法 - Modified RBP 特徵萃取 
# (對應論文 Section 3.3 Feature Engineering)
# ==========================================
def calculate_rbp(epoch_signal, fs=500):
    """
    計算單一 6秒 Epoch 的 6 個修改後頻帶相對功率 (RBP)。
    """
    # 論文定義的 6 個頻帶，特別包含 Zaeta (16-24 Hz)
    bands = {
        'Delta': (0.5, 4),
        'Theta': (4, 8),
        'Alpha': (8, 16),
        'Zaeta': (16, 24), 
        'Beta': (24, 30),
        'Gamma': (30, 45)
    }
    
    rbp_features = []
    
    # 針對 19 個通道，逐一使用 Welch 方法計算 PSD
    for channel_signal in epoch_signal:
        freqs, psd = welch(channel_signal, fs=fs, nperseg=fs*2) 
        
        # 計算總功率 (0.5 - 45 Hz)
        total_idx = np.logical_and(freqs >= 0.5, freqs <= 45)
        total_power = np.sum(psd[total_idx])
        
        channel_rbp = []
        for band, (fmin, fmax) in bands.items():
            band_idx = np.logical_and(freqs >= fmin, freqs <= fmax)
            band_power = np.sum(psd[band_idx])
            channel_rbp.append(band_power / total_power) # 計算該頻帶相對功率
            
        rbp_features.append(channel_rbp)
        
    # 將 19 個通道特徵進行平均，產出該 epoch 的 6 個特徵
    return np.mean(rbp_features, axis=0) 

# ==========================================
# 步驟 2: 建立 TCN-LSTM 混合深度學習模型 
# (對應論文 Section 3.5 & Table 1)
# ==========================================
def build_tcn_lstm_model():
    inputs = Input(shape=(6, 1)) # 輸入層接收 6 個 RBP 特徵
    
    # --- TCN 區塊 1 ---
    x1 = Conv1D(filters=32, kernel_size=7, padding='same', dilation_rate=1)(inputs)
    x1 = BatchNormalization()(x1)
    x1 = Activation('relu')(x1)
    x1 = SpatialDropout1D(0.2)(x1)
    
    # --- TCN 區塊 2 (殘差連接準備) ---
    x2 = Conv1D(filters=32, kernel_size=7, padding='same')(x1)
    x2 = BatchNormalization()(x2)
    x2 = Activation('relu')(x2)
    x2 = SpatialDropout1D(0.2)(x2)
    
    # 殘差相加 (Residual Connection)
    res_skip = Conv1D(filters=32, kernel_size=1, padding='same')(inputs)
    x = Add()([x2, res_skip])
    
    # --- LSTM 區塊 ---
    x = LSTM(units=64)(x) 
    
    # --- Dense 分類區塊 ---
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(192, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.2)(x)
    
    # 輸出層：3 分類 (Healthy=0, AD=1, FTD=2)
    outputs = Dense(3, activation='softmax')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model

# ==========================================
# 步驟 3: 主程式 - 批次讀取本地資料與前處理
# ==========================================
if __name__ == "__main__":
    # 🌟 設定你的本地資料夾路徑 (請確認 participants.tsv 在此目錄下)
    dataset_path = "C:/Users/skes98055/Desktop/openneuo/1"
    
    # 1. 讀取 participants.tsv 解析標籤
    tsv_path = os.path.join(dataset_path, "participants.tsv")
    print(f"正在讀取標籤檔案: {tsv_path}")
    participants_df = pd.read_csv(tsv_path, sep='\t')
    
    # 建立標籤對應: C(Healthy)=0, A(Alzheimer)=1, F(Frontotemporal)=2
    label_map = {'C': 0, 'A': 1, 'F': 2}
    subject_to_label = {}
    for index, row in participants_df.iterrows():
        sub_id = row['participant_id'] 
        group = row['Group']           
        if group in label_map:
            subject_to_label[sub_id] = label_map[group]

    # 2. 精準抓取本地端的原始 .set 檔案 (避開 derivatives 資料夾)
    search_pattern = os.path.join(dataset_path, "sub-*", "eeg", "*.set")
    set_files = glob.glob(search_pattern)
    print(f"總共找到 {len(set_files)} 個原始腦波檔案準備進行處理...")

    X_features_list = []
    y_labels_list = []

    # 3. 開始迴圈處理每一位受試者
    for file_path in set_files:
        # 從路徑提取 sub-xxx 
        sub_id = os.path.basename(os.path.dirname(os.path.dirname(file_path)))
        
        if sub_id not in subject_to_label:
            continue
            
        current_label = subject_to_label[sub_id]
        print(f"\n[{sub_id}] 標籤: {current_label} | 開始前處理...")
        
        try:
            # (A) MNE 讀取資料並保留 EEG 通道
            raw = mne.io.read_raw_eeglab(file_path, preload=True)
            raw.pick(['eeg']) 
            
            # (B) 0.5 Hz 至 45 Hz Butterworth 帶通濾波
            iir_params = dict(order=4, ftype='butter')
            raw.filter(l_freq=0.5, h_freq=45.0, method='iir', iir_params=iir_params)
            
            # (C) 切割為 6 秒長度，重疊 50% (3秒)
            epochs = mne.make_fixed_length_epochs(raw, duration=6.0, overlap=3.0)
            epochs_data = epochs.get_data() 
            
            # (D) 針對該病患的所有 Epoch 進行 PSD 特徵萃取 (加入 tqdm 進度條)
            for epoch_signal in tqdm(epochs_data, desc=f"萃取 {sub_id} RBP 特徵", leave=False):
                rbp_feature = calculate_rbp(epoch_signal, fs=500)
                X_features_list.append(rbp_feature)
                y_labels_list.append(current_label)
                
        except Exception as e:
            print(f"處理 {sub_id} 時發生錯誤: {e}")

    # 轉為 Numpy 陣列
    X_features = np.array(X_features_list)
    y_labels = np.array(y_labels_list)
    print(f"\n✅ 特徵萃取完成！特徵矩陣總維度: {X_features.shape}")

    # ==========================================
    # 步驟 4: 資料正規化與模型訓練
    # ==========================================
    print("\n開始進行資料正規化與切割...")
    # One-hot Encoding
    y_encoded = to_categorical(y_labels, num_classes=3)

    # Min-Max 正規化
    scaler = MinMaxScaler()
    X_normalized = scaler.fit_transform(X_features)

    # Reshape 符合模型輸入要求 (Samples, 6, 1)
    X_reshaped = X_normalized.reshape(-1, 6, 1)

    # 80% Train, 10% Val, 10% Test
    X_train, X_temp, y_train, y_temp = train_test_split(X_reshaped, y_encoded, test_size=0.2, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    print("開始訓練 TCN-LSTM 模型...")
    model = build_tcn_lstm_model()
    
    # 參數設定: Adam 優化器 (LR=0.0001), Batch Size = 32
    optimizer = Adam(learning_rate=0.0001)
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    # 訓練模型 (為了測試順利，epochs 先設為 10，正式跑可調到 50)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,       
        batch_size=32,   
        callbacks=[early_stop]
    )

    # 評估測試集結果
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"\n🎉 最終測試集準確率 (Test Accuracy): {test_acc:.4f}")
