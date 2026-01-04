import os
import numpy as np
import tensorflow as tf
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import LearningRateScheduler
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Layer, MultiHeadAttention, Dense, LayerNormalization, Dropout
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import seaborn as sns

tf.keras.backend.set_floatx('float32')
os.makedirs('results/models', exist_ok=True)
os.makedirs('results/confusion_matrices', exist_ok=True)
metrics_df = pd.DataFrame(columns=[
    'Seed', 'Test_Accuracy', 'Test_Precision', 'Test_Recall', 'Test_F1',
    'Augmented_Test_Accuracy', 'Augmented_Test_Precision', 'Augmented_Test_Recall', 'Augmented_Test_F1'
])
    excel_file = "G:/Paper/image/RSS/3m/3m.xlsx"
    df = pd.read_excel(excel_file, header=None)
    rss_data = df.iloc[:, 1:301].values.astype(np.float32)
    labels = df.iloc[:, 0].values
    n_samples = len(rss_data)
    print(f"加载的 RSS 数据样本数: {n_samples}")
    print(f"rss_data 形状: {rss_data.shape}")

    image_dir = "G:/Paper/image/RSS/3m/GAF"
    images = []
    for filename in sorted(os.listdir(image_dir)):
        if filename.startswith("GAF_") and filename.endswith(".png"):
            img_path = os.path.join(image_dir, filename)
            img = Image.open(img_path).convert('L')
            img = img.resize((128, 128))
            img_array = np.array(img, dtype=np.float32) / 255.0
            images.append(img_array)

    gaf_images = np.array(images)
    print(f"加载的 GAF 图像数量: {len(gaf_images)}")
    print(f"gaf_images 形状: {gaf_images.shape}")

    assert len(rss_data) == len(gaf_images), "RSS 数据和 GAF 图像数量不匹配！"

    def add_noise(data, noise_factor=0.05):
        noise = np.random.normal(0, noise_factor, data.shape).astype(np.float32)
        return data + noise

    def time_series_augmentation(rss_data, flip_prob=0.5, fold_factor=0.1, shift_prob=0.3):
        augmented_data = rss_data.copy().astype(np.float32)
        if np.random.rand() < flip_prob:
            augmented_data = augmented_data[:, ::-1, :]
        if np.random.rand() < 0.5:
            start_idx = np.random.randint(0, augmented_data.shape[1] // 2)
            end_idx = np.random.randint(augmented_data.shape[1] // 2, augmented_data.shape[1])
            scale = np.random.uniform(1 - fold_factor, 1 + fold_factor)
            augmented_data[:, start_idx:end_idx, :] *= scale
        if np.random.rand() < shift_prob:
            shift = np.random.randint(-20, 20)
            augmented_data = np.roll(augmented_data, shift, axis=1)
        return augmented_data

    def image_augmentation(gaf_images, flip_prob=0.5, rotate_prob=0.3, brightness_prob=0.3):
        augmented_images = gaf_images.copy().astype(np.float32)
        if np.random.rand() < flip_prob:
            augmented_images = augmented_images[:, ::-1, :, :]
        if np.random.rand() < flip_prob:
            augmented_images = augmented_images[:, :, ::-1, :]
        if np.random.rand() < rotate_prob:
            k = np.random.choice([1, 2, 3])
            augmented_images = np.rot90(augmented_images, k, axes=(1, 2))
        if np.random.rand() < brightness_prob:
            factor = np.random.uniform(0.7, 1.3)
            augmented_images = np.clip(augmented_images * factor, 0, 1)
        return augmented_images

    rss_data = (rss_data - np.mean(rss_data, axis=1, keepdims=True)) / np.std(rss_data, axis=1, keepdims=True)
    rss_data = add_noise(rss_data, noise_factor=0.05)
    rss_data = rss_data.reshape(-1, 300, 1).astype(np.float32)

    if len(gaf_images.shape) == 3:
        gaf_images = gaf_images.reshape(-1, 128, 128, 1).astype(np.float32)

    y_onehot = to_categorical(labels_new, num_classes=5).astype(np.float32)
    X_train_val_rss, X_test_rss, X_train_val_img, X_test_img, y_train_val, y_test = train_test_split(
        rss_data, gaf_images, y_onehot, test_size=0.15, stratify=labels_new, random_state=seed
    )
    X_train_rss, X_val_rss, X_train_img, X_val_img, y_train, y_val = train_test_split(
        X_train_val_rss, X_train_val_img, y_train_val, test_size=0.1765, stratify=y_train_val, random_state=seed
    )

    print(f"训练集大小: {len(X_train_rss)}, 验证集大小: {len(X_val_rss)}, 测试集大小: {len(X_test_rss)}")
    print(f"X_train_rss shape: {X_train_rss.shape}")
    print(f"X_train_img shape: {X_train_img.shape}")

    def augment_data(X_rss, X_img, y, augmentation_factor=5.16):
        num_classes = y.shape[1]
        y_int = np.argmax(y, axis=1)
        augmented_rss = []
        augmented_img = []
        augmented_labels = []

        class_indices = [np.where(y_int == i)[0] for i in range(num_classes)]
        class_counts = [len(indices) for indices in class_indices]
        print(f"原始类别分布: {class_counts}")

        target_samples_per_class = int(max(class_counts) * augmentation_factor)
        print(f"每个类别的目标增强样本数: {target_samples_per_class}")

        for class_idx in range(num_classes):
            indices = class_indices[class_idx]
            current_rss = X_rss[indices]
            current_img = X_img[indices]
            current_labels = y[indices]

            num_existing = len(indices)
            num_to_generate = target_samples_per_class - num_existing

            if num_to_generate <= 0:
                augmented_rss.append(current_rss)
                augmented_img.append(current_img)
                augmented_labels.append(current_labels)
            else:
                augmented_rss.append(current_rss)
                augmented_img.append(current_img)
                augmented_labels.append(current_labels)

                for _ in range(num_to_generate):
                    idx = np.random.randint(0, num_existing)
                    rss_sample = current_rss[idx:idx + 1]
                    img_sample = current_img[idx:idx + 1]

                    rss_augmented = time_series_augmentation(rss_sample)
                    rss_augmented = add_noise(rss_augmented, noise_factor=0.05)
                    img_augmented = image_augmentation(img_sample)

                    augmented_rss.append(rss_augmented)
                    augmented_img.append(img_augmented)
                    augmented_labels.append(current_labels[idx:idx + 1])

        augmented_rss = np.concatenate(augmented_rss, axis=0)
        augmented_img = np.concatenate(augmented_img, axis=0)
        augmented_labels = np.concatenate(augmented_labels, axis=0)

        print(f"增强后的总样本数: {len(augmented_rss)}")
        print(f"增强后类别分布: {np.sum(augmented_labels, axis=0)}")

        return augmented_rss, augmented_img, augmented_labels

    X_train_rss_extended, X_train_img_extended, y_train_extended = augment_data(
        X_train_rss, X_train_img, y_train, augmentation_factor=5.16
    )

    print(f"增强后的训练集大小: {len(X_train_rss_extended)}")
    print(f"X_train_rss_extended shape: {X_train_rss_extended.shape}")
    print(f"X_train_img_extended shape: {X_train_img_extended.shape}")
    print(f"y_train_extended shape: {y_train_extended.shape}")

    X_test_rss_augmented, X_test_img_augmented, y_test_augmented = augment_data(
        X_test_rss, X_test_img, y_test, augmentation_factor=5.16
    )

    print(f"增强后的测试集大小: {len(X_test_rss_augmented)}")
    print(f"X_test_rss_augmented shape: {X_test_rss_augmented.shape}")
    print(f"X_test_img_augmented shape: {X_test_img_augmented.shape}")
    print(f"y_test_augmented shape: {y_test_augmented.shape}")

    def augment_tf(rss, img, label, weight):
        rss = tf.cast(rss, tf.float32)
        img = tf.cast(img, tf.float32)
        label = tf.cast(label, tf.float32)
        weight = tf.cast(weight, tf.float32)
        if tf.random.uniform(()) < 0.5:
            rss = tf.reverse(rss, axis=[1])
        if tf.random.uniform(()) < 0.3:
            shift = tf.random.uniform((), -20, 20, dtype=tf.int32)
            rss = tf.roll(rss, shift, axis=1)
        rss += tf.random.normal(tf.shape(rss), mean=0, stddev=0.05, dtype=tf.float32)
        if tf.random.uniform(()) < 0.5:
            img = tf.image.flip_left_right(img)
        if tf.random.uniform(()) < 0.5:
            img = tf.image.flip_up_down(img)
        if tf.random.uniform(()) < 0.3:
            img = tf.image.rot90(img, k=tf.random.uniform((), 1, 4, dtype=tf.int32))
        if tf.random.uniform(()) < 0.3:
            factor = tf.random.uniform((), 0.7, 1.3)
            img = tf.clip_by_value(img * factor, 0, 1)
        return rss, img, label, weight

    class TransformerEncoder(layers.Layer):
        def __init__(self, num_heads, d_model, ff_dim, dropout_rate=0.1, **kwargs):
            super(TransformerEncoder, self).__init__(**kwargs)
            self.num_heads = num_heads
            self.d_model = d_model
            self.ff_dim = ff_dim
            self.dropout_rate = dropout_rate

            self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)
            self.ffn = tf.keras.Sequential([
                layers.Dense(ff_dim, activation='relu'),
                layers.Dense(d_model)
            ])
            self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
            self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
            self.dropout1 = layers.Dropout(dropout_rate)
            self.dropout2 = layers.Dropout(dropout_rate)

        def call(self, inputs, training):
            attn_output = self.att(inputs, inputs)
            attn_output = self.dropout1(attn_output, training=training)
            out1 = self.layernorm1(inputs + attn_output)
            ffn_output = self.ffn(out1)
            ffn_output = self.dropout2(ffn_output, training=training)
            return self.layernorm2(out1 + ffn_output)

        def get_config(self):
            config = super(TransformerEncoder, self).get_config()
            config.update({
                'num_heads': self.num_heads,
                'd_model': self.d_model,
                'ff_dim': self.ff_dim,
                'dropout_rate': self.dropout_rate
            })
            return config

    class SelfAttention(Layer):
        def __init__(self, d_model, num_heads, dropout_rate=0.3, **kwargs):
            super(SelfAttention, self).__init__(**kwargs)
            self.d_model = d_model
            self.num_heads = num_heads
            self.dropout_rate = dropout_rate

            assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

            self.attention = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)
            self.layernorm = LayerNormalization(epsilon=1e-6)
            self.dropout = Dropout(dropout_rate)

        def call(self, inputs, training=False):
            inputs_expanded = tf.expand_dims(inputs, axis=1)
            attn_output = self.attention(inputs_expanded, inputs_expanded)
            attn_output = tf.squeeze(attn_output, axis=1)
            attn_output = self.dropout(attn_output, training=training)
            output = self.layernorm(inputs + attn_output)
            return output

        def get_config(self):
            config = super(SelfAttention, self).get_config()
            config.update({
                'd_model': self.d_model,
                'num_heads': self.num_heads,
                'dropout_rate': self.dropout_rate
            })
            return config

    def create_multimodal_model(rss_shape=(300, 1), img_shape=(128, 128, 1), num_classes=5):
        rss_input = layers.Input(shape=rss_shape, dtype=tf.float32)
        x_rss = layers.GRU(32, return_sequences=True, kernel_regularizer=regularizers.l2(0.001))(rss_input)
        x_rss = layers.BatchNormalization()(x_rss)
        x_rss = layers.GRU(32, return_sequences=True, kernel_regularizer=regularizers.l2(0.001))(x_rss)
        x_rss = layers.BatchNormalization()(x_rss)
        x_rss = layers.GRU(32)(x_rss)
        x_rss = layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.001))(x_rss)
        x_rss = layers.Dropout(0.3)(x_rss)

        img_input = layers.Input(shape=img_shape, dtype=tf.float32)
        x_img = layers.Conv2D(256, (3, 3), activation='relu', padding='same', kernel_regularizer=regularizers.l2(0.001))(img_input)
        x_img = layers.BatchNormalization()(x_img)
        x_img = layers.AveragePooling2D((2, 2))(x_img)
        x_img = layers.Conv2D(256, (3, 3), activation='relu', padding='same', kernel_regularizer=regularizers.l2(0.001))(x_img)
        x_img = layers.BatchNormalization()(x_img)
        x_img = layers.AveragePooling2D((2, 2))(x_img)
        x_img = layers.Conv2D(256, (3, 3), activation='relu', padding='same', kernel_regularizer=regularizers.l2(0.001))(x_img)
        x_img = layers.BatchNormalization()(x_img)
        x_img = layers.AveragePooling2D((2, 2))(x_img)
        x_img = layers.Conv2D(256, (3, 3), activation='relu', padding='same', kernel_regularizer=regularizers.l2(0.001))(x_img)
        x_img = layers.Reshape((-1, x_img.shape[-1]))(x_img)
        x_img = TransformerEncoder(num_heads=8, d_model=256, ff_dim=1024, dropout_rate=0.3)(x_img)
        x_img = TransformerEncoder(num_heads=8, d_model=256, ff_dim=1024, dropout_rate=0.3)(x_img)
        x_img = TransformerEncoder(num_heads=8, d_model=256, ff_dim=1024, dropout_rate=0.3)(x_img)
        x_img = layers.GlobalAveragePooling1D()(x_img)
        x_img = layers.Dense(1024, activation='relu', kernel_regularizer=regularizers.l2(0.001))(x_img)
        x_img = layers.Dropout(0.3)(x_img)
        d_model_fusion = 256
        num_heads_fusion = 8
        combined = layers.Concatenate()([x_rss, x_img])
        attention_layer = SelfAttention(d_model=d_model_fusion, num_heads=num_heads_fusion, dropout_rate=0.3)
        fused = attention_layer(combined)
        x = layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.001))(fused)
        x = layers.Dropout(0.4)(x)
        x = layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.001))(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(num_classes, activation='softmax')(x)
        return models.Model([rss_input, img_input], outputs)
    model = create_multimodal_model(rss_shape=(300, 1), img_shape=(128, 128, 1))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                  metrics=['accuracy'])

    def cosine_decay_with_warmup(epoch, total_epochs=400, warmup_epochs=30, initial_lr=0.0003):
        if epoch < warmup_epochs:
            return initial_lr * (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
            return initial_lr * 0.5 * (1 + np.cos(np.pi * progress))
    lr_scheduler = LearningRateScheduler(cosine_decay_with_warmup)
    history = model.fit(
        train_dataset,
        epochs=400,
        validation_data=([X_val_rss, X_val_img], y_val),
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=50, restore_best_weights=True),
            lr_scheduler
        ],
        verbose=1
    )

    test_loss, test_accuracy = model.evaluate([X_test_rss, X_test_img], y_test, verbose=0)
    print(f"Seed {seed} - 原始测试集准确率: {test_accuracy:.4f}")
    test_loss_augmented, test_accuracy_augmented = model.evaluate([X_test_rss_augmented, X_test_img_augmented], y_test_augmented, verbose=0)
    print(f"Seed {seed} - 增强后的测试集准确率: {test_accuracy_augmented:.4f}")
    y_pred_test = model.predict([X_test_rss, X_test_img], verbose=0)
    y_pred_classes_test = np.argmax(y_pred_test, axis=1)
    y_true_classes_test = np.argmax(y_test, axis=1)
    test_precision = precision_score(y_true_classes_test, y_pred_classes_test, average='macro', zero_division=0)
    test_recall = recall_score(y_true_classes_test, y_pred_classes_test, average='macro', zero_division=0)
    test_f1 = f1_score(y_true_classes_test, y_pred_classes_test, average='macro', zero_division=0)
    y_pred_augmented = model.predict([X_test_rss_augmented, X_test_img_augmented], verbose=0)
    y_pred_classes_augmented = np.argmax(y_pred_augmented, axis=1)
    y_true_classes_augmented = np.argmax(y_test_augmented, axis=1)
    augmented_precision = precision_score(y_true_classes_augmented, y_pred_classes_augmented, average='macro', zero_division=0)
    augmented_recall = recall_score(y_true_classes_augmented, y_pred_classes_augmented, average='macro', zero_division=0)
    augmented_f1 = f1_score(y_true_classes_augmented, y_pred_classes_augmented, average='macro', zero_division=0)
    model_path = os.path.join('results/models', f'RSS_3m.h5')
    model.save(model_path)
    print(f"模型已保存为 {model_path}")
    y_pred = model.predict([X_test_rss_augmented, X_test_img_augmented], verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test_augmented, axis=1)
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    class_labels = ['SI', 'MI', 'WF', 'SF', 'MF']
    plt.figure(figsize=(6, 6))
    sns.heatmap(cm_percentage, annot=True, fmt='.4f', cmap='Blues',
                xticklabels=class_labels, yticklabels=class_labels,
                annot_kws={"size": 16}, cbar=False)
    plt.xticks(fontsize=16)
    plt.yticks(rotation=0, fontsize=16)
    # plt.title(f'Confusion Matrix (Seed {seed})')
    # plt.xlabel('Predicted')
    # plt.ylabel('True')

metrics_df.to_csv('results/metrics.csv', index=False)
print("所有实验的评估指标已保存到 results/metrics.csv")