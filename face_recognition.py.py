import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from skimage.feature import hog, local_binary_pattern


def extract_hog_features(images):
    """
    HOG: Histogram of Oriented Gradients
    Captures edge and shape information of the face.
    """
    features = []
    for img in images:
        image = img.reshape(24, 24)
        hog_feat = hog(
            image,
            orientations=8,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm='L2-Hys'
        )
        features.append(hog_feat)
    return np.array(features)


def extract_lbp_features(images, P=8, R=1, n_bins=256):
    """
    LBP: Local Binary Pattern
    Captures local texture information of the face.
    LBP compares a pixel with its neighbors and generates texture descriptors.
    P: number of neighbour points
    R: radius
    """
    features = []
    for img in images:
        image = img.reshape(24, 24)
        lbp = local_binary_pattern(image, P=P, R=R, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
        hist = hist.astype(float)
        hist /= (hist.sum() + 1e-6)  # normalize
        features.append(hist)
    return np.array(features)



x_data = np.loadtxt("data/x24x24.txt", skiprows=2)
y_data = np.loadtxt("data/y24x24.txt", skiprows=2)
z_data = np.loadtxt("data/z24x24.txt", skiprows=2)

data = np.vstack((x_data, y_data, z_data))
print("Data shape:", data.shape)

X = data[:, :576]        # 576 pixels
y = data[:, -6]          # class label (0-47)
X_raw = X.copy()         # keep original pixels for visualization

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Number of classes:", len(set(y)))


print("\nPreparing feature sets...")

# 1. Raw pixels
scaler_raw = StandardScaler()
X_raw_scaled = scaler_raw.fit_transform(X)
print(f"Raw pixel feature shape : {X_raw_scaled.shape}")

# 2. HOG
print("Extracting HOG features...")
X_hog = extract_hog_features(X)
scaler_hog = StandardScaler()
X_hog_scaled = scaler_hog.fit_transform(X_hog)
print(f"HOG feature shape       : {X_hog_scaled.shape}")

# 3. LBP
print("Extracting LBP features...")
X_lbp = extract_lbp_features(X)    
scaler_lbp = StandardScaler()
X_lbp_scaled = scaler_lbp.fit_transform(X_lbp)
print(f"LBP feature shape       : {X_lbp_scaled.shape}")


indices = np.arange(len(y))
_, _, _, _, idx_train, idx_test = train_test_split(
    X_raw_scaled, y, indices, test_size=0.2, random_state=42
)

def split(X_scaled):
    return (X_scaled[idx_train], X_scaled[idx_test],
            y[idx_train], y[idx_test])

X_train_raw, X_test_raw, y_train, y_test = split(X_raw_scaled)
X_train_hog, X_test_hog, _, _            = split(X_hog_scaled)
X_train_lbp, X_test_lbp, _, _            = split(X_lbp_scaled)

print(f"\nTrain size: {X_train_raw.shape[0]}  |  Test size: {X_test_raw.shape[0]}")



def train_and_evaluate(X_train, X_test, y_train, y_test, label):
    print(f"\n{'─'*50}")
    print(f"Feature: {label}")

    # Decision Tree
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    acc_dt = accuracy_score(y_test, dt.predict(X_test))
    print(f"  Decision Tree  : {acc_dt:.4f}")

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    acc_rf = accuracy_score(y_test, rf.predict(X_test))
    print(f"  Random Forest  : {acc_rf:.4f}")

    # ANN
    ann = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation='relu',
        solver='adam',
        max_iter=500,
        early_stopping=True,
        random_state=42
    )
    ann.fit(X_train, y_train)
    y_pred_ann = ann.predict(X_test)
    acc_ann = accuracy_score(y_test, y_pred_ann)
    print(f"  ANN            : {acc_ann:.4f}")

    return acc_dt, acc_rf, acc_ann, ann, y_pred_ann


acc_raw = train_and_evaluate(X_train_raw, X_test_raw, y_train, y_test, "Raw Pixels")
acc_hog = train_and_evaluate(X_train_hog, X_test_hog, y_train, y_test, "HOG")
acc_lbp = train_and_evaluate(X_train_lbp, X_test_lbp, y_train, y_test, "LBP")

# unpack
acc_dt_raw, acc_rf_raw, acc_ann_raw, ann_raw, y_pred_raw = acc_raw
acc_dt_hog, acc_rf_hog, acc_ann_hog, ann_hog, y_pred_hog = acc_hog
acc_dt_lbp, acc_rf_lbp, acc_ann_lbp, ann_lbp, y_pred_lbp = acc_lbp



feature_labels = ["Raw Pixels", "HOG", "LBP"]
dt_scores  = [acc_dt_raw,  acc_dt_hog,  acc_dt_lbp]
rf_scores  = [acc_rf_raw,  acc_rf_hog,  acc_rf_lbp]
ann_scores = [acc_ann_raw, acc_ann_hog, acc_ann_lbp]

x = np.arange(len(feature_labels))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 6))
bars1 = ax.bar(x - width, dt_scores,  width, label='Decision Tree', color='#4C72B0', edgecolor='black')
bars2 = ax.bar(x,          rf_scores,  width, label='Random Forest', color='#55A868', edgecolor='black')
bars3 = ax.bar(x + width,  ann_scores, width, label='ANN',           color='#C44E52', edgecolor='black')

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')

ax.set_ylim(0, 1.1)
ax.set_xticks(x)
ax.set_xticklabels(feature_labels, fontsize=12)
ax.set_ylabel("Accuracy", fontsize=12)
ax.set_title("Model Comparison: Raw Pixels vs HOG vs LBP", fontsize=13, fontweight='bold')
ax.axhline(y=1/48, color='gray', linestyle='--', alpha=0.6, label='Random baseline (1/48)')
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig("model_comparison_all.png", dpi=150)
plt.show()
print("Saved: model_comparison_all.png")


np.random.seed(0)
random_indices = np.random.choice(len(idx_test), 5, replace=False)

fig, axes = plt.subplots(1, 5, figsize=(15, 4))
for i, idx in enumerate(random_indices):
    original_image = X_raw[idx_test[idx]].reshape(24, 24)
    true_label  = int(y_test[idx_test[idx] if False else idx])
    pred_raw    = int(y_pred_raw[idx])
    pred_hog    = int(y_pred_hog[idx])
    pred_lbp    = int(y_pred_lbp[idx])

    axes[i].imshow(original_image, cmap='gray')
    axes[i].set_title(
        f"True: {int(y_test[idx])}\n"
        f"Raw: {pred_raw}  HOG: {pred_hog}\n"
        f"LBP: {pred_lbp}",
        fontsize=8
    )
    axes[i].axis('off')

fig.suptitle("ANN Predictions — Raw vs HOG vs LBP", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("face_predictions_all.png", dpi=150)
plt.show()
print("Saved: face_predictions_all.png")


print("\n" + "=" * 55)
print(f"{'Feature':<15} {'Dec. Tree':>10} {'Rnd Forest':>12} {'ANN':>8}")
print("─" * 55)
for label, dt, rf, ann_ in [
    ("Raw Pixels", acc_dt_raw, acc_rf_raw, acc_ann_raw),
    ("HOG",        acc_dt_hog, acc_rf_hog, acc_ann_hog),
    ("LBP",        acc_dt_lbp, acc_rf_lbp, acc_ann_lbp),
]:
    print(f"{label:<15} {dt:>10.4f} {rf:>12.4f} {ann_:>8.4f}")
print("=" * 55)