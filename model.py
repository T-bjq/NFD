```python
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
from tensorflow.keras.layers import Layer, MultiHeadAttention, LayerNormalization, Dropout
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import seaborn as sns

tf.keras.backend.set_floatx('float32')

os.makedirs('results/models', exist_ok=True)
os.makedirs('results/confusion_matrices', exist_ok=True)

metrics_df = pd.DataFrame(columns=[
    'Seed', 'Test_Accuracy', 'Test_Precision', 'Test_Recall', 'Test_F1'
])

seed = 42
np.random.seed(seed)
tf.random.set_seed(seed)

excel_file = "G:/Paper/image/RSS/3m/3m.xlsx"
df = pd.read_excel(excel_file, header=None)

rss_data = df.iloc[:, 1:301].values.astype(np.float32)
labels = df.iloc[:, 0].values

label_mapping = {
    1: 0,
    2: 1,
    6: 2,
    7: 3,
    8: 4
}
labels_new = np.array([label_mapping[label] for label in labels], dtype=np.int32)

n_samples = len(rss_data)
print(f"加载的 RSS 数据样本数: {n_samples}")
print(f"rss_data 形状: {rss_data.shape}")

image_dir = "G:/Paper/image/RSS/3m/GASF"
images = []

for filename in sorted(os.listdir(image_dir)):
    if filename.startswith("GASF_") and filename.endswith(".png"):
        img_path = os.path.join(image_dir, filename)
        img = Image.open(img_path).convert('L')
        img = img.resize((128, 128))
        img_array = np.array(img, dtype=np.float32) / 255.0
        images.append(img_array)

gasf_images = np.array(images)

print(f"加载的 GASF 图像数量: {len(gasf_images)}")
print(f"gasf_images 形状: {gasf_images.shape}")

assert len(rss_data) == len(gasf_images), "RSS 数据和 GASF 图像数量不匹配！"

rss_mean = np.mean(rss_data, axis=1, keepdims=True)
rss_std = np.std(rss_data, axis=1, keepdims=True)
rss_std[rss_std == 0] = 1e-8
rss_data = (rss_data - rss_mean) / rss_std
rss_data = rss_data.reshape(-1, 300, 1).astype(np.float32)

if len(gasf_images.shape) == 3:
    gasf_images = gasf_images.reshape(-1, 128, 128, 1).astype(np.float32)

y_onehot = to_categorical(labels_new, num_classes=5).astype(np.float32)

X_train_val_rss, X_test_rss, X_train_val_img, X_test_img, y_train_val, y_test = train_test_split(
    rss_data,
    gasf_images,
    y_onehot,
    test_size=0.15,
    stratify=labels_new,
    random_state=seed
)

y_train_val_labels = np.argmax(y_train_val, axis=1)

X_train_rss, X_val_rss, X_train_img, X_val_img, y_train, y_val = train_test_split(
    X_train_val_rss,
    X_train_val_img,
    y_train_val,
    test_size=0.1765,
    stratify=y_train_val_labels,
    random_state=seed
)

print(f"训练集大小: {len(X_train_rss)}, 验证集大小: {len(X_val_rss)}, 测试集大小: {len(X_test_rss)}")
print(f"X_train_rss shape: {X_train_rss.shape}")
print(f"X_train_img shape: {X_train_img.shape}")


class TransformerEncoder(layers.Layer):
    def __init__(self, num_heads, d_model, ff_dim, dropout_rate=0.1, **kwargs):
        super(TransformerEncoder, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.d_model = d_model
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate

        self.att = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads
        )
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation='relu'),
            layers.Dense(d_model)
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)

    def call(self, inputs, training=False):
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

        self.attention = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads
        )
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

    x_rss = layers.GRU(
        32,
        return_sequences=True,
        kernel_regularizer=regularizers.l2(0.001)
    )(rss_input)
    x_rss = layers.BatchNormalization()(x_rss)

    x_rss = layers.GRU(
        32,
        return_sequences=True,
        kernel_regularizer=regularizers.l2(0.001)
    )(x_rss)
    x_rss = layers.BatchNormalization()(x_rss)

    x_rss = layers.GRU(32)(x_rss)
    x_rss = layers.Dense(
        512,
        activation='relu',
        kernel_regularizer=regularizers.l2(0.001)
    )(x_rss)
    x_rss = layers.Dropout(0.3)(x_rss)

    img_input = layers.Input(shape=img_shape, dtype=tf.float32)

    x_img = layers.Conv2D(
        256,
        (3, 3),
        activation='relu',
        padding='same',
        kernel_regularizer=regularizers.l2(0.001)
    )(img_input)
    x_img = layers.BatchNormalization()(x_img)
    x_img = layers.AveragePooling2D((2, 2))(x_img)

    x_img = layers.Conv2D(
        256,
        (3, 3),
        activation='relu',
        padding='same',
        kernel_regularizer=regularizers.l2(0.001)
    )(x_img)
    x_img = layers.BatchNormalization()(x_img)
    x_img = layers.AveragePooling2D((2, 2))(x_img)

    x_img = layers.Conv2D(
        256,
        (3, 3),
        activation='relu',
        padding='same',
        kernel_regularizer=regularizers.l2(0.001)
    )(x_img)
    x_img = layers.BatchNormalization()(x_img)
    x_img = layers.AveragePooling2D((2, 2))(x_img)

    x_img = layers.Conv2D(
        256,
        (3, 3),
        activation='relu',
        padding='same',
        kernel_regularizer=regularizers.l2(0.001)
    )(x_img)

    x_img = layers.Reshape((-1, x_img.shape[-1]))(x_img)

    x_img = TransformerEncoder(
        num_heads=8,
        d_model=256,
        ff_dim=1024,
        dropout_rate=0.3
    )(x_img)

    x_img = TransformerEncoder(
        num_heads=8,
        d_model=256,
        ff_dim=1024,
        dropout_rate=0.3
    )(x_img)

    x_img = TransformerEncoder(
        num_heads=8,
        d_model=256,
        ff_dim=1024,
        dropout_rate=0.3
    )(x_img)

    x_img = layers.GlobalAveragePooling1D()(x_img)

    x_img = layers.Dense(
        1024,
        activation='relu',
        kernel_regularizer=regularizers.l2(0.001)
    )(x_img)
    x_img = layers.Dropout(0.3)(x_img)

    combined = layers.Concatenate()([x_rss, x_img])

    attention_layer = SelfAttention(
        d_model=1536,
        num_heads=8,
        dropout_rate=0.3
    )

    fused = attention_layer(combined)

    x = layers.Dense(
        256,
        activation='relu',
        kernel_regularizer=regularizers.l2(0.001)
    )(fused)
    x = layers.Dropout(0.4)(x)

    x = layers.Dense(
        512,
        activation='relu',
        kernel_regularizer=regularizers.l2(0.001)
    )(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return models.Model([rss_input, img_input], outputs)


model = create_multimodal_model(
    rss_shape=(300, 1),
    img_shape=(128, 128, 1),
    num_classes=5
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)


def cosine_decay_with_warmup(epoch, total_epochs=400, warmup_epochs=30, initial_lr=0.0003):
    if epoch < warmup_epochs:
        return initial_lr * (epoch + 1) / warmup_epochs

    progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
    return initial_lr * 0.5 * (1 + np.cos(np.pi * progress))


lr_scheduler = LearningRateScheduler(cosine_decay_with_warmup)

history = model.fit(
    [X_train_rss, X_train_img],
    y_train,
    epochs=400,
    validation_data=([X_val_rss, X_val_img], y_val),
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=50,
            restore_best_weights=True
        ),
        lr_scheduler
    ],
    verbose=1
)

test_loss, test_accuracy = model.evaluate(
    [X_test_rss, X_test_img],
    y_test,
    verbose=0
)

print(f"Seed {seed} - 测试集准确率: {test_accuracy:.4f}")

y_pred_test = model.predict([X_test_rss, X_test_img], verbose=0)
y_pred_classes_test = np.argmax(y_pred_test, axis=1)
y_true_classes_test = np.argmax(y_test, axis=1)

test_precision = precision_score(
    y_true_classes_test,
    y_pred_classes_test,
    average='macro',
    zero_division=0
)

test_recall = recall_score(
    y_true_classes_test,
    y_pred_classes_test,
    average='macro',
    zero_division=0
)

test_f1 = f1_score(
    y_true_classes_test,
    y_pred_classes_test,
    average='macro',
    zero_division=0
)

metrics_df.loc[len(metrics_df)] = [
    seed,
    test_accuracy,
    test_precision,
    test_recall,
    test_f1
]

model_path = os.path.join('results/models', 'RSS_3m_GASF.h5')
model.save(model_path)

print(f"模型已保存为 {model_path}")

cm = confusion_matrix(y_true_classes_test, y_pred_classes_test)
cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

class_labels = ['SI', 'MI', 'WF', 'SF', 'MF']

plt.figure(figsize=(6, 6))
sns.heatmap(
    cm_percentage,
    annot=True,
    fmt='.4f',
    cmap='Blues',
    xticklabels=class_labels,
    yticklabels=class_labels,
    annot_kws={"size": 16},
    cbar=False
)

plt.xticks(fontsize=16)
plt.yticks(rotation=0, fontsize=16)
plt.tight_layout()

confusion_matrix_path = os.path.join(
    'results/confusion_matrices',
    'RSS_3m_GASF_confusion_matrix.png'
)

plt.savefig(confusion_matrix_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"混淆矩阵已保存为 {confusion_matrix_path}")

metrics_df.to_csv('results/metrics.csv', index=False)

print("所有实验的评估指标已保存到 results/metrics.csv")
```
