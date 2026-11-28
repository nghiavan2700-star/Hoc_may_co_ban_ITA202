# LAB 5: THUẬT TOÁN DỰA TRÊN KHOẢNG CÁCH VÀ CÂY QUYẾT ĐỊNH

import matplotlib.pyplot as plt

from sklearn.datasets import load_iris, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report



iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)
# BÀI 1: PHÂN LOẠI VỚI K-NEAREST NEIGHBORS (KNN)

print("\n" + "=" * 55)
print("BÀI 1: PHÂN LOẠI VỚI KNN")
print("=" * 55)

knn_model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)
knn_model.fit(X_train, y_train)

y_pred_knn = knn_model.predict(X_test)

knn_accuracy = accuracy_score(y_test, y_pred_knn)

print("Độ chính xác của mô hình KNN:", round(knn_accuracy, 4))

# BÀI 2: GOM CỤM VỚI K-MEANS

print("\n" + "=" * 55)
print("BÀI 2: GOM CỤM VỚI K-MEANS")
print("=" * 55)

X_blobs, y_blobs = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=0.8,
    random_state=42
)
kmeans_model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans_model.fit_predict(X_blobs)

centroids = kmeans_model.cluster_centers_

print("Số cụm được tạo:", kmeans_model.n_clusters)
print("Tọa độ các tâm cụm:")
print(centroids)

plt.figure(figsize=(8, 6))

plt.scatter(
    X_blobs[:, 0],
    X_blobs[:, 1],
    c=cluster_labels,
    cmap="viridis",
    s=35,
    label="Các điểm dữ liệu"
)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    c="red",
    marker="X",
    s=200,
    edgecolors="black",
    label="Tâm cụm (Centroids)"
)

plt.title("K-Means Clustering - 3 Clusters")
plt.xlabel("Đặc trưng 1")
plt.ylabel("Đặc trưng 2")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.show()

# BÀI 3: PHÂN LOẠI VỚI CÂY QUYẾT ĐỊNH

print("\n" + "=" * 55)
print("BÀI 3: PHÂN LOẠI VỚI CÂY QUYẾT ĐỊNH")
print("=" * 55)

tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train, y_train)

y_pred_tree = tree_model.predict(X_test)

tree_accuracy = accuracy_score(y_test, y_pred_tree)

print("Độ chính xác của KNN:", round(knn_accuracy, 4))
print("Độ chính xác của Decision Tree:", round(tree_accuracy, 4))

print("\nClassification Report - Decision Tree:")
print(
    classification_report(
        y_test,
        y_pred_tree,
        target_names=iris.target_names,
        zero_division=0
    )
)
# BÀI 4: XÂY DỰNG QUY TRÌNH HOÀN CHỈNH - LỰA CHỌN MÔ HÌNH

print("\n" + "=" * 55)
print("BÀI 4: ĐÁNH GIÁ VÀ LỰA CHỌN MÔ HÌNH")
print("=" * 55)


def evaluate_models(X_train, X_test, y_train, y_test):
    """
    Huấn luyện và đánh giá 3 mô hình:
    - Logistic Regression
    - K-Nearest Neighbors (KNN)
    - Decision Tree

    Trả về độ chính xác (accuracy) của từng mô hình.
    """

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42)
        ),
        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5)
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }

    results = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        results[model_name] = accuracy

    return results


model_results = evaluate_models(
    X_train,
    X_test,
    y_train,
    y_test
)

print("KẾT QUẢ ĐÁNH GIÁ CÁC MÔ HÌNH:")
for model_name, accuracy in model_results.items():
    print(f"{model_name}: {accuracy:.4f}")

best_model = max(model_results, key=model_results.get)

print("\nMô hình có độ chính xác cao nhất:", best_model)
print("Accuracy:", round(model_results[best_model], 4))


# NHẬN XÉT BÀI 3: SO SÁNH KNN VÀ DECISION TREE

print("\n" + "=" * 55)
print("NHẬN XÉT KNN VÀ DECISION TREE")
print("=" * 55)

print("""
1. KNN:
- Ưu điểm:
  + Dễ hiểu và dễ triển khai.
  + Không cần xây dựng quy tắc phân loại phức tạp trong quá trình huấn luyện.
- Nhược điểm:
  + Dự đoán có thể chậm khi dữ liệu lớn vì phải tính khoảng cách.
  + Nhạy cảm với thang đo của các đặc trưng và giá trị K được chọn.

2. Decision Tree:
- Ưu điểm:
  + Dễ trực quan hóa và giải thích bằng các nhánh quyết định.
  + Không bắt buộc phải chuẩn hóa dữ liệu.
  + Dự đoán thường nhanh.
- Nhược điểm:
  + Có thể bị overfitting nếu cây quá sâu.
  + Kết quả có thể thay đổi khi dữ liệu huấn luyện thay đổi.

Kết luận:
- KNN phù hợp khi dữ liệu không quá lớn và các điểm dữ liệu có quan hệ
  khoảng cách rõ ràng.
- Decision Tree phù hợp khi cần giải thích các quy tắc ra quyết định.
- Nên lựa chọn mô hình dựa trên kết quả đánh giá và yêu cầu thực tế.
""")
