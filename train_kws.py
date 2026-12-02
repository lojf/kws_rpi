import os
import librosa
import numpy as np
import sklearn
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, log_loss
import joblib

# Konfiguration
SR = 16000
DURATION = 1.0
SAMPLES = int(SR * DURATION)
N_MFCC = 13
TEST_SIZE = 0.2
RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)

klasser = ["Lager_1", "Lager_2", "Stop", "Unknown", "Noise"]


def time_shift(audio, max_shift=1600):
    """Forskyder lyden tilfældigt frem eller tilbage (~100 ms ved 1600 samples)."""
    shift = np.random.randint(-max_shift, max_shift)
    return np.roll(audio, shift)


def add_noise(audio, noise_level=0.003):
    """Tilføjer en lille smule tilfældigt hvid støj."""
    noise = np.random.randn(len(audio))
    return audio + noise_level * noise


def extract_mfcc(audio, sr=SR):
    """Udtrækker fladtrykt MFCC-vektor (identisk med inference i script.py)."""
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=512,
        hop_length=250
    )
    return mfcc.flatten()


# ---------------------------------------------------------
# 1. Indlæs alle originale lydfiler først
# ---------------------------------------------------------
print("Indlæser originale lydfiler fra ./lyd_data/ ...")

X_raw = []
y_raw = []

for klasse_idx, klasse_navn in enumerate(klasser):
    mappe = f"./lyd_data/{klasse_navn}/"

    if not os.path.exists(mappe):
        print(f"Mappen '{mappe}' findes ikke. Springer over.")
        continue

    for fil in sorted(os.listdir(mappe)):
        if not fil.lower().endswith(".wav"):
            continue

        fil_sti = os.path.join(mappe, fil)
        try:
            y_sound, _ = librosa.load(fil_sti, sr=SR, mono=True)

            if len(y_sound) < SAMPLES:
                y_sound = np.pad(y_sound, (0, SAMPLES - len(y_sound)), mode='constant')
            else:
                y_sound = y_sound[:SAMPLES]

            X_raw.append(y_sound)
            y_raw.append(klasse_idx)
        except Exception as e:
            print(f"Kunne ikke indlæse {fil_sti}: {e}")

X_raw = np.array(X_raw)
y_raw = np.array(y_raw)

if len(X_raw) == 0:
    raise RuntimeError("Ingen .wav-filer fundet i ./lyd_data/. Tjek stien.")

print(f"Indlæst {len(X_raw)} originale lydklip.")
for k, v in sorted(Counter(y_raw).items()):
    print(f" - {klasser[k]}: {v} filer")
print("-" * 40)

# ---------------------------------------------------------
# 2. Split i træning og test FØR data augmentation
# ---------------------------------------------------------
X_train_audio, X_test_audio, y_train_raw, y_test = train_test_split(
    X_raw, y_raw, test_size=TEST_SIZE, stratify=y_raw, random_state=RANDOM_STATE
)

# ---------------------------------------------------------
# 3. Feature-ekstraktion + Augmentation (kun på træningssæt)
# ---------------------------------------------------------
print("Udtrækker MFCC-features (augmenterer kun træningssættet)...")

X_train = []
y_train = []

for audio, klasse_idx in zip(X_train_audio, y_train_raw):
    klasse_navn = klasser[klasse_idx]

    # Originalt klip
    X_train.append(extract_mfcc(audio))
    y_train.append(klasse_idx)

    # Augmentér kun kommando-ordene i træningssættet
    if klasse_navn not in ["Unknown", "Noise"]:
        y_shifted = time_shift(audio, max_shift=1600)
        X_train.append(extract_mfcc(y_shifted))
        y_train.append(klasse_idx)

        y_noisy = add_noise(y_shifted, noise_level=0.003)
        X_train.append(extract_mfcc(y_noisy))
        y_train.append(klasse_idx)

X_train = np.array(X_train)
y_train = np.array(y_train)

# Testsættet forbliver 100% uaugmenteret
X_test = np.array([extract_mfcc(audio) for audio in X_test_audio])

print(f"Træningssæt efter augmentation: {X_train.shape}")
print(f"Testsæt (rene usete optagelser): {X_test.shape}")
print("-" * 40)

# ---------------------------------------------------------
# 4. Skalering og træning af MLP (1:1 med scikit-learn defaults + fuld historik)
# ---------------------------------------------------------
print("Skalerer features med StandardScaler...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 10% valideringssplit (identisk med scikit-learn's default validation_fraction=0.1)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.1, stratify=y_train, random_state=RANDOM_STATE
)

print("Træner MLP (Neuralt Netværk)...")
clf = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation='relu',
    solver='adam',
    alpha=0.01,
    learning_rate_init=0.001,
    random_state=RANDOM_STATE
)

# Parametre der matcher jeres oprindelige MLPClassifier 100%
max_iter = 500
batch_size = min(200, len(X_tr))  # scikit-learn default batch_size er 200
n_iter_no_change = 15
tol = 1e-4
alle_klasser = np.unique(y_train)

train_losses, val_losses = [], []
train_accs, val_accs = [], []

best_val_score = -np.inf
no_improvement_count = 0
best_coefs = None
best_intercepts = None

for epoch in range(max_iter):
    # Bland træningsdata for hver epoch (shuffle=True er default i MLPClassifier)
    indices = np.random.permutation(len(X_tr))
    X_tr_shuffled = X_tr[indices]
    y_tr_shuffled = y_tr[indices]

    # Træn i mini-batches
    for i in range(0, len(X_tr), batch_size):
        X_batch = X_tr_shuffled[i:i + batch_size]
        y_batch = y_tr_shuffled[i:i + batch_size]
        clf.partial_fit(X_batch, y_batch, classes=alle_klasser)

    # Beregn Loss inkl. L2 regularisering (identisk med scikit-learn's interne loss)
    y_tr_prob = clf.predict_proba(X_tr)
    y_val_prob = clf.predict_proba(X_val)

    l2_tr = (0.5 * clf.alpha * sum(np.sum(w ** 2) for w in clf.coefs_)) / len(X_tr)
    l2_val = (0.5 * clf.alpha * sum(np.sum(w ** 2) for w in clf.coefs_)) / len(X_val)

    t_loss = log_loss(y_tr, y_tr_prob, labels=alle_klasser) + l2_tr
    v_loss = log_loss(y_val, y_val_prob, labels=alle_klasser) + l2_val

    # Beregn Accuracy
    t_acc = accuracy_score(y_tr, clf.predict(X_tr))
    v_acc = accuracy_score(y_val, clf.predict(X_val))

    train_losses.append(t_loss)
    val_losses.append(v_loss)
    train_accs.append(t_acc)
    val_accs.append(v_acc)

    # Early stopping logik (identisk med scikit-learn's early_stopping=True)
    if v_acc > best_val_score + tol:
        best_val_score = v_acc
        no_improvement_count = 0
        best_coefs = [w.copy() for w in clf.coefs_]
        best_intercepts = [b.copy() for b in clf.intercepts_]
    else:
        no_improvement_count += 1

    if no_improvement_count >= n_iter_no_change:
        print(f"Early stopping udløst ved epoch {epoch + 1} (bedste val accuracy: {best_val_score:.4f})")
        break

# Gendan de bedste vægte (identisk med scikit-learn ved early stopping)
if best_coefs is not None:
    clf.coefs_ = best_coefs
    clf.intercepts_ = best_intercepts

# ---------------------------------------------------------
# 5. Plots, evaluering og eksport til RPi 4
# ---------------------------------------------------------
plt.figure(figsize=(12, 5))

# Venstre plot: Loss (Train vs. Val)
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='train', color='tab:blue', lw=1.5)
plt.plot(val_losses, label='val', color='tab:orange', lw=1.5)
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.4)

# Højre plot: Accuracy (Train vs. Val)
plt.subplot(1, 2, 2)
plt.plot(train_accs, label='train accuracy', color='tab:blue', lw=1.5)
plt.plot(val_accs, label='val accuracy', color='tab:orange', lw=1.5)
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig("training_history.png", dpi=300)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\nAccuracy på uset testsæt: {acc * 100:.2f}%")
print("\nKlassifikationsrapport:")
print(classification_report(y_test, y_pred, target_names=klasser, digits=3))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=klasser)

fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='d')
plt.title("Confusion Matrix - Keyword Spotting (MLP)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)

joblib.dump({'model': clf, 'scaler': scaler}, 'kws_model.joblib')
print("\nGemte 'kws_model.joblib', 'training_history.png' og 'confusion_matrix.png'!")
print(f"Trænet med scikit-learn {sklearn.__version__}, numpy {np.__version__} (skal matche RPi 4).")
