"""
ITA202 - Học máy cơ bản
LAB 6: ĐÁNH GIÁ VÀ CẢI THIỆN MÔ HÌNH

Cài đặt thư viện nếu máy chưa có:
    pip install numpy matplotlib scikit-learn

"""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits, load_breast_cancer, load_wine
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    cross_val_score,
    GridSearchCV,
    train_test_split
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report

# BÀI 1: NHẬN BIẾT OVERFITTING VÀ UNDERFITTING

def bai_1():
    print("\n" + "=" * 65)
    print("BÀI 1: NHẬN BIẾT OVERFITTING VÀ UNDERFITTING")
    print("=" * 65)

    # Tạo dữ liệu giả theo hàm sin có thêm nhiễu
    np.random.seed(42)
    X = np.sort(np.random.uniform(-np.pi, np.pi, 100)).reshape(-1, 1)
    y = np.sin(X).ravel() + np.random.normal(0, 0.2, 100)

    # Dùng nhiều điểm liên tục để vẽ đường dự đoán
    X_plot = np.linspace(-np.pi, np.pi, 500).reshape(-1, 1)

    degrees = [1, 4, 15]
    titles = {
        1: "Bac 1 - Underfitting",
        4: "Bac 4 - Good fit",
        15: "Bac 15 - Overfitting"
    }

    plt.figure(figsize=(15, 4))

    for i, degree in enumerate(degrees, start=1):
        model = Pipeline([
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("linear", LinearRegression())
        ])

        model.fit(X, y)
        y_pred = model.predict(X_plot)

        plt.subplot(1, 3, i)
        plt.scatter(X, y, color="steelblue", alpha=0.7,
                    label="Du lieu thuc te")
        plt.plot(X_plot, np.sin(X_plot), "g--",
                 label="Ham sin ban dau")
        plt.plot(X_plot, y_pred, "r",
                 label=f"Du doan bac {degree}")
        plt.title(titles[degree])
        plt.xlabel("X")
        plt.ylabel("y")
        plt.legend()
        plt.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig("bai1_overfitting_underfitting.png", dpi=150)
    plt.show()

    print("Da ve va luu bieu do: bai1_overfitting_underfitting.png")
    print("\nNhan xet:")
    print("- Bac 1: Mo hinh qua don gian, khong theo kip dang cong cua du lieu.")
    print("  Day la Underfitting, co Bias cao.")
    print("- Bac 4: Mo hinh mo ta duoc xu huong chung cua du lieu.")
    print("  Day la muc do phu hop tot (Good fit).")
    print("- Bac 15: Mo hinh qua phuc tap, co the bam sat ca nhieu ngau nhien.")
    print("  Day la Overfitting, co Variance cao.")

# BÀI 2: ĐÁNH GIÁ MÔ HÌNH VỚI CROSS-VALIDATION

def bai_2():
    print("\n" + "=" * 65)
    print("BÀI 2: CROSS-VALIDATION VỚI DECISION TREE")
    print("=" * 65)

    # Tải dữ liệu digits
    digits = load_digits()
    X = digits.data
    y = digits.target

    # Khởi tạo mô hình Decision Tree
    model = DecisionTreeClassifier(random_state=42)

    # Đánh giá bằng 5-fold Cross-Validation
    scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

    print("Accuracy cua 5 lan Cross-Validation:")
    print(scores)

    print(f"\nAccuracy trung binh: {scores.mean():.4f}")
    print(f"Do lech chuan:       {scores.std():.4f}")

# BÀI 3: TINH CHỈNH SIÊU THAM SỐ VỚI GRID SEARCH

def bai_3():
    print("\n" + "=" * 65)
    print("BÀI 3: GRID SEARCH VỚI K-NEAREST NEIGHBORS (KNN)")
    print("=" * 65)

    # Tải dữ liệu breast_cancer
    cancer = load_breast_cancer()
    X = cancer.data
    y = cancer.target

    # Dùng Pipeline để chuẩn hóa dữ liệu bên trong từng fold,
    # tránh rò rỉ dữ liệu trong quá trình Cross-Validation.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier())
    ])

    # Các tham số cần tinh chỉnh theo đề bài
    param_grid = {
        "knn__n_neighbors": range(1, 21),
        "knn__weights": ["uniform", "distance"]
    }

    # GridSearchCV với k = 5
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    grid_search.fit(X, y)

    print("Bo tham so tot nhat:")
    print({
        "n_neighbors": grid_search.best_params_["knn__n_neighbors"],
        "weights": grid_search.best_params_["knn__weights"]
    })

    print(f"\nAccuracy cao nhat (5-fold CV): {grid_search.best_score_:.4f}")


# BÀI 4: XÂY DỰNG VÀ TỐI ƯU MÔ HÌNH SVC

def bai_4():
    print("\n" + "=" * 65)
    print("BÀI 4: XÂY DỰNG VÀ TỐI ƯU MÔ HÌNH SVC")
    print("=" * 65)

    # 1. Tải dữ liệu wine
    wine = load_wine()
    X = wine.data
    y = wine.target

    # 2. Chia dữ liệu thành Train và Test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"So mau Train: {X_train.shape[0]}")
    print(f"So mau Test:  {X_test.shape[0]}")

    # 3 + 4. Chuẩn hóa dữ liệu và sử dụng SVC.
    # Đặt StandardScaler trong Pipeline để GridSearchCV chỉ
    # học tham số chuẩn hóa từ phần dữ liệu Train của mỗi fold.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC())
    ])

    # 5. Tinh chỉnh C và kernel bằng GridSearchCV
    param_grid = {
        "svc__C": [0.1, 1, 10, 100],
        "svc__kernel": ["linear", "rbf", "poly"]
    }

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    # 6. GridSearchCV tự động huấn luyện lại mô hình tốt nhất
    # trên toàn bộ tập Train vì refit mặc định là True.
    grid_search.fit(X_train, y_train)

    print("\nBo tham so tot nhat:")
    print({
        "C": grid_search.best_params_["svc__C"],
        "kernel": grid_search.best_params_["svc__kernel"]
    })
    print(f"Accuracy trung binh tot nhat tren Train (CV): "
          f"{grid_search.best_score_:.4f}")

    # 7. Dự đoán trên tập Test và in classification_report
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    print("\nClassification Report tren tap Test:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=wine.target_names,
        zero_division=0
    ))

# CHẠY TOÀN BỘ LAB 6

if __name__ == "__main__":
    bai_1()
    bai_2()
    bai_3()
    bai_4()

    print("\n" + "=" * 65)
    print("DA HOAN THANH LAB 6")
    print("=" * 65)
