#!/usr/bin/env python
# coding: utf-8

# In[5]:


# === OT điều chuẩn entropy trên Two Moons (baseline) ===
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from scipy.spatial.distance import cdist
from scipy.optimize import minimize_scalar

def sinkhorn_knopp(a, b, C, reg, numIter=1000, tol=1e-9):
    K = np.exp(-C / reg)
    u = np.ones_like(a)
    v = np.ones_like(b)
    for _ in range(numIter):
        u_prev = u
        u = a / (K @ v)
        v = b / (K.T @ u)
        if np.linalg.norm(u - u_prev, 1) < tol:
            break
    return np.diag(u) @ K @ np.diag(v)

def compute_cost_matrix(Xs, Xt):
    return cdist(Xs, Xt, metric='sqeuclidean')

# GCG algorithm
def generalized_conditional_gradient(f_grad, g_func, B_proj, gamma0, eta, lam, max_iter=100, tol=1e-6):
    gamma = gamma0
    for k in range(max_iter):
        grad_f = f_grad(gamma)

        # Solve subproblem via Sinkhorn (linearization + g)
        gamma_star = B_proj(grad_f, lam)

        delta_gamma = gamma_star - gamma

        # Line search
        def objective(alpha):
            return (np.sum((gamma + alpha * delta_gamma) * grad_f) +
                    lam * g_func(gamma + alpha * delta_gamma))

        res = minimize_scalar(objective, bounds=(0, 1), method='bounded')
        alpha_k = res.x

        gamma = gamma + alpha_k * delta_gamma

        if np.linalg.norm(alpha_k * delta_gamma) < tol:
            break
    return gamma

# ========== Dataset: Two Moons + Rotation ==========
def generate_two_moons(n_samples=150, noise=0.05, angle_deg=30):
    Xs, ys = make_moons(n_samples=n_samples, noise=noise)
    theta = np.radians(angle_deg)
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta),  np.cos(theta)]])
    Xt = Xs @ rot.T
    return Xs, ys, Xt

# ========== Main ==========
n = 150
eta = 0.1  # weight for entropy term
lam = 0.05  # regularization weight

Xs, ys, Xt = generate_two_moons(n_samples=n, angle_deg=45)
a = np.ones(n) / n
b = np.ones(n) / n
C = compute_cost_matrix(Xs, Xt)

# Initial plan: uniform
gamma0 = np.outer(a, b)

# f(γ) = ⟨γ, C⟩ + η * entropy(γ)
def f_grad(gamma):
    return C + eta * np.log(np.maximum(gamma, 1e-10))

def entropy(gamma):
    return np.sum(gamma * np.log(np.maximum(gamma, 1e-10)))

def g_func(gamma):
    return entropy(gamma)

def B_proj(grad_f, lam):
    # Solve min ⟨γ, grad_f⟩ + λ * entropy(γ), γ ∈ B (transport polytope)
    return sinkhorn_knopp(a, b, grad_f, reg=lam)

gamma_opt = generalized_conditional_gradient(f_grad, g_func, B_proj, gamma0, eta, lam)

# Visualization
plt.figure(figsize=(8, 4))
plt.subplot(121)
plt.title("Nguồn (source)")
plt.scatter(Xs[:, 0], Xs[:, 1], c=ys, cmap='coolwarm')
plt.subplot(122)
plt.title("Đích (target)")
plt.scatter(Xt[:, 0], Xt[:, 1], c=ys, cmap='coolwarm')
plt.show()


# In[6]:


# Hiển thị ma trận kế hoạch vận chuyển để kiểm tra cấu trúc γ
np.set_printoptions(precision=3, suppress=True, threshold=np.inf, linewidth=np.inf)
print("Ma trận kế hoạch vận chuyển (gamma_opt):")
print(gamma_opt)


# In[7]:


# Áp dụng γ để vận chuyển điểm nguồn sang miền đích (barycentric projection)
bary_proj = gamma_opt @ Xt  # shape: (n_source, 2)

# Vẽ
plt.figure(figsize=(8, 8))
plt.title("Barycentric Projection của Source → Target")
plt.scatter(Xs[:, 0], Xs[:, 1], c='blue', label='Source', alpha=0.5)
plt.scatter(Xt[:, 0], Xt[:, 1], c='red', label='Target', alpha=0.5)
plt.scatter(bary_proj[:, 0], bary_proj[:, 1], c='green', label='Projected Source', alpha=0.8)

# Vẽ các mũi tên từ source → projected source
for i in range(n):
    plt.arrow(Xs[i, 0], Xs[i, 1],
              bary_proj[i, 0] - Xs[i, 0],
              bary_proj[i, 1] - Xs[i, 1],
              head_width=0.02, head_length=0.02, fc='gray', ec='gray', alpha=0.5)

plt.legend()
plt.axis('equal')
plt.show()


# In[ ]:


# === OT entropy + Laplacian để giữ cấu trúc cục bộ ===
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from scipy.spatial.distance import cdist
from scipy.optimize import minimize_scalar
from sklearn.neighbors import kneighbors_graph

# ========== Sinkhorn-Knopp Algorithm ==========

def sinkhorn_knopp(a, b, C, reg, numIter=1000, tol=1e-9):
    K = np.exp(-C / reg)
    u = np.ones_like(a)
    v = np.ones_like(b)
    for _ in range(numIter):
        u_prev = u
        u = a / (K @ v)
        v = b / (K.T @ u)
        if np.linalg.norm(u - u_prev, 1) < tol:
            break
    return np.diag(u) @ K @ np.diag(v)

# ========== Compute Cost Matrix ==========

def compute_cost_matrix(Xs, Xt):
    return cdist(Xs, Xt, metric='sqeuclidean')

# ========== Laplacian Regularization ==========

# Tạo ma trận Laplacian từ Xs (source)
def compute_graph_laplacian(X, n_neighbors=10):
    W = kneighbors_graph(X, n_neighbors=n_neighbors, mode='connectivity', include_self=True)
    W = 0.5 * (W + W.T)  # Đảm bảo đối xứng
    D = np.diag(np.array(W.sum(axis=1)).flatten())
    L = D - W.toarray()
    return L

# Regularizer Laplacian: Tr(γᵗ L γ)
def laplacian_regularizer(gamma, L):
    return np.trace(gamma.T @ L @ gamma)

# ========== GCG Algorithm ==========

def generalized_conditional_gradient(f_grad, g_func, B_proj, gamma0, eta, lam, max_iter=100, tol=1e-6):
    gamma = gamma0
    for k in range(max_iter):
        grad_f = f_grad(gamma)

        # Solve subproblem via Sinkhorn (linearization + g)
        gamma_star = B_proj(grad_f, lam)

        delta_gamma = gamma_star - gamma

        # Line search
        def objective(alpha):
            return (np.sum((gamma + alpha * delta_gamma) * grad_f) +
                    lam * g_func(gamma + alpha * delta_gamma))

        res = minimize_scalar(objective, bounds=(0, 1), method='bounded')
        alpha_k = res.x

        gamma = gamma + alpha_k * delta_gamma

        if np.linalg.norm(alpha_k * delta_gamma) < tol:
            break
    return gamma

# ========== Dataset: Two Moons + Rotation ==========

def generate_two_moons(n_samples=150, noise=0.05, angle_deg=30):
    Xs, ys = make_moons(n_samples=n_samples, noise=noise)
    theta = np.radians(angle_deg)
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta),  np.cos(theta)]])
    Xt = Xs @ rot.T
    return Xs, ys, Xt

# ========== Main ==========

n = 150
eta = 0.1  # weight for entropy term
lam = 0.05  # regularization weight

# Tạo dữ liệu two moons và xoay miền đích
Xs, ys, Xt = generate_two_moons(n_samples=n, angle_deg=45)

# Tính toán ma trận Laplacian cho miền nguồn
L = compute_graph_laplacian(Xs)

# Phân phối đều ban đầu cho γ (plan transport)
a = np.ones(n) / n
b = np.ones(n) / n
C = compute_cost_matrix(Xs, Xt)

# Initial plan: uniform
gamma0 = np.outer(a, b)

# f(γ) = ⟨γ, C⟩ + η * entropy(γ)
def f_grad(gamma):
    return C + eta * np.log(np.maximum(gamma, 1e-10))

# Entropy term
def entropy(gamma):
    return np.sum(gamma * np.log(np.maximum(gamma, 1e-10)))

# Tổng hợp regularizer Laplacian
def g_func(gamma):
    return entropy(gamma) + laplacian_regularizer(gamma, L)

# Hàm chiếu B: dùng Sinkhorn-Knopp để tìm γ tối ưu
def B_proj(grad_f, lam):
    # Solve min ⟨γ, grad_f⟩ + λ * entropy(γ), γ ∈ B (transport polytope)
    return sinkhorn_knopp(a, b, grad_f, reg=lam)

# Tối ưu γ bằng thuật toán GCG
gamma_opt = generalized_conditional_gradient(f_grad, g_func, B_proj, gamma0, eta, lam)

# Visualization
plt.figure(figsize=(8, 4))
plt.subplot(121)
plt.title("Nguồn (source)")
plt.scatter(Xs[:, 0], Xs[:, 1], c=ys, cmap='coolwarm')
plt.subplot(122)
plt.title("Đích (target)")
plt.scatter(Xt[:, 0], Xt[:, 1], c=ys, cmap='coolwarm')
plt.show()


# In[ ]:


# === OT tuyến tính (linprog) để tham chiếu nghiệm chính xác ===
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from scipy.spatial.distance import cdist
from scipy.optimize import linprog

# === Dataset: Two Moons + Rotation ===
def generate_two_moons(n_samples=150, noise=0.05, angle_deg=45):
    Xs, ys = make_moons(n_samples=n_samples, noise=noise)
    theta = np.radians(angle_deg)
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta),  np.cos(theta)]])
    Xt = Xs @ rot.T
    return Xs, ys, Xt

# === Compute cost matrix ===
def compute_cost_matrix(Xs, Xt):
    return cdist(Xs, Xt, metric='sqeuclidean')

# === Solve OT by Linear Programming ===
def solve_ot_lp(a, b, C):
    n = len(a)
    c = C.flatten()  # vector hóa chi phí

    # Ràng buộc: A_eq @ x = b_eq
    A_eq = []
    b_eq = []

    # Tổng hàng = a
    for i in range(n):
        row = np.zeros((n, n))
        row[i, :] = 1
        A_eq.append(row.flatten())
        b_eq.append(a[i])

    # Tổng cột = b
    for j in range(n):
        col = np.zeros((n, n))
        col[:, j] = 1
        A_eq.append(col.flatten())
        b_eq.append(b[j])

    A_eq = np.array(A_eq)
    b_eq = np.array(b_eq)

    # Biến γ ≥ 0
    bounds = [(0, None)] * (n * n)

    # Giải bằng linprog
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    gamma = res.x.reshape(n, n)
    return gamma

# === Main ===
n = 150
Xs, ys, Xt = generate_two_moons(n_samples=n, angle_deg=45)
a = np.ones(n) / n
b = np.ones(n) / n
C = compute_cost_matrix(Xs, Xt)

gamma_lp = solve_ot_lp(a, b, C)

# === Kiểm tra chuẩn hàng/cột ===
print("Tổng mỗi hàng:", gamma_lp.sum(axis=1))  # ≈ 1/n
print("Tổng mỗi cột:", gamma_lp.sum(axis=0))
print("Tổng toàn bộ:", gamma_lp.sum())         # ≈ 1.0



# In full ma trận γ
np.set_printoptions(precision=3, suppress=True)
print("Ma trận kế hoạch vận chuyển (gamma_lp):\n", gamma_lp)


# ## Thích nghi miền như một bài toán vận chuyển
# 
# Trong bài toán thích nghi miền, ta giả định tồn tại hai phân phối xác suất chung khác nhau:
# 
# - $P_s(x_s, y)$ cho miền nguồn (source domain) $\Omega_s$  
# - $P_t(x_t, y)$ cho miền đích (target domain) $\Omega_t$
# 
# Ký hiệu $\mu_s$ và $\mu_t$ lần lượt là phân phối biên (marginal distributions) trên $X$ của hai miền.  
# Hàm gán nhãn đúng (true labeling function), hay hàm quyết định Bayes, tại mỗi miền lần lượt là $f_s$ và $f_t$.
# 
# Phần lớn các phương pháp thích nghi miền đều dựa trên ít nhất một trong hai giả định sau:
# 
# ### Lệch nhãn (Class imbalance)
# 
# Phân phối nhãn khác nhau giữa hai miền:
# $$
# P_s(y) \ne P_t(y)
# $$
# 
# Nhưng phân phối điều kiện của dữ liệu theo nhãn là giống nhau:
# $$
# P_s(x_s \mid y) = P_t(x_t \mid y)
# $$
# 
# ### Covariate shift
# 
# Phân phối điều kiện của nhãn theo dữ liệu là giống nhau:
# $$
# P_s(y \mid x_s) = P_t(y \mid x_t)
# $$
# 
# Hay tương đương:
# $$
# f_s = f_t = f
# $$
# 
# Tuy nhiên, phân phối dữ liệu ở hai miền là khác nhau:
# $$
# P_s(x_s) \ne P_t(x_t)
# $$
# 
# Để các kỹ thuật thích nghi hoạt động hiệu quả, sự khác biệt này phải không quá lớn [1].
# 
# Trong các ứng dụng thực tế, sự sai lệch giữa miền nguồn và miền đích thường ảnh hưởng đến cả phân phối biên và điều kiện.
# 
# Trong nghiên cứu này, chúng tôi giả định rằng sự sai lệch giữa miền được gây ra bởi một hàm biến đổi không biết trước, có thể phi tuyến, ký hiệu là:
# $$
# T: \Omega_s \rightarrow \Omega_t
# $$
# 
# Hàm biến đổi này có thể mang ý nghĩa vật lý, ví dụ như:
# 
# - Thay đổi điều kiện thu nhận dữ liệu (camera, cảm biến)
# - Trôi thiết bị, nhiễu nhiệt, v.v.
# 
# Hoặc cũng có thể do quá trình sinh dữ liệu ngẫu nhiên mà ta không quan sát được.
# 
# Thêm vào đó, chúng tôi giả định rằng phép biến đổi $T$ giữ nguyên thông tin nhãn, tức là:
# $$
# P_s(y \mid x_s) = P_t(y \mid T(x_s))
# $$
# 
# Điều này đồng nghĩa với việc hàm quyết định Bayes ở hai miền liên kết qua hàm biến đổi $T$, cụ thể:
# $$
# f_t(T(x)) = f_s(x)
# $$
# 
# Một cách nhìn khác về phép biến đổi $T$ là qua góc nhìn xác suất:  
# Hàm $T$ đưa phân phối $\mu$ đến phân phối ảnh của nó, ký hiệu là $T_\# \mu$, tức là:
# $$
# T_\# \mu(x) = \mu(T^{-1}(x)), \quad \forall x \in \Omega_t
# $$
# 
# Nói cách khác, $T$ đẩy phân phối từ không gian nguồn đến không gian đích,  
# và được hiểu như một phép đẩy theo (push-forward) phân phối xác suất.
# 

# 

# $$
# \textbf{Ánh xạ vận chuyển (Transport Map):}
# $$
# 
# T được gọi là ánh xạ vận chuyển (transport map) hoặc đẩy tiến (push-forward) từ $\mu_s$ đến $\mu_t$ nếu $T_\# \mu_s = \mu_t$ (như minh họa trong Hình 2.a). Với giả định này, các điểm dữ liệu trong tập $X_t$ được lấy từ cùng một hàm mật độ xác suất (PDF) như $T_\# \mu_s$. Điều này mang đến một cách tiếp cận có nguyên lý để giải bài toán thích nghi (adaptation):
# 
# - Ước lượng $\mu_s$ và $\mu_t$ từ các tập $X_s$ và $X_t$ (Phương trình (6))
# - Tìm ánh xạ vận chuyển $T$ từ $\mu_s$ đến $\mu_t$
# - Sử dụng ánh xạ $T$ để vận chuyển các mẫu có nhãn $X_s$ và huấn luyện bộ phân loại từ chúng
# 
# Việc tìm kiếm $T$ trong toàn bộ không gian các biến đổi có thể là bài toán không khả thi về tính toán, vì vậy cần đặt ra một số ràng buộc. Ở đây, chúng tôi đề xuất rằng $T$ nên được chọn sao cho tối thiểu hóa chi phí vận chuyển $C(T)$, được biểu diễn bởi:
# 
# $$
# C(T) = \int_{\Omega_s} c(x, T(x))\, d\mu(x)
# $$
# 
# Trong đó, hàm chi phí $c : \Omega_s \times \Omega_t \to \mathbb{R}_+$ là một hàm đo khoảng cách trên không gian metric $\Omega$. $C(T)$ có thể được hiểu là năng lượng cần thiết để di chuyển khối xác suất $\mu(x)$ từ $x$ đến $T(x)$.
# 
# ---
# 
# $$
# \textbf{Bài toán vận chuyển tối ưu (Optimal Transport)}
# $$
# 
# Bài toán tìm ánh xạ $T$ sao cho chi phí là nhỏ nhất đã được nghiên cứu trong lý thuyết trước đây. Chẳng hạn, bài toán vận chuyển tối ưu theo Monge được định nghĩa là:
# 
# $$
# T_0 = \arg\min_T \int_{\Omega_s} c(x, T(x))\, d\mu(x) \quad \text{s.t. } T_\# \mu_s = \mu_t
# $$
# 
# ---
# 
# $$
# \textbf{Công thức Kantorovich – Một dạng lồi (Convex Relaxation)}
# $$
# 
# Phiên bản của Kantorovich là một dạng lồi của bài toán Monge. Ta định nghĩa $\Pi$ là tập các liên kết xác suất (probabilistic couplings) trong không gian $P(\Omega_s \times \Omega_t)$ với phân phối biên là $\mu_s$ và $\mu_t$.
# 
# Bài toán Kantorovich tìm một kế hoạch vận chuyển $\gamma \in \Pi$ sao cho:
# 
# $$
# \gamma_0 = \arg\min_{\gamma \in \Pi} \int_{\Omega_s \times \Omega_t} c(x_s, x_t)\, d\gamma(x_s, x_t)
# $$
# 
# Trong công thức này, $\gamma$ có thể hiểu là một phân phối xác suất chung có phân phối biên là $\mu_s$ và $\mu_t$ (như minh họa ở Hình 2.b). $\gamma_0$ còn được gọi là kế hoạch vận chuyển.
# 
# ---
# 
# $$
# \textbf{Khoảng cách Wasserstein (Wasserstein Distance)}
# $$
# 
# Nó cho phép định nghĩa khoảng cách Wasserstein cấp $p$ giữa $\mu_s$ và $\mu_t$:
# 
# $$
# W_p(\mu_s, \mu_t) = \left( \inf_{\gamma \in \Pi} \int_{\Omega_s \times \Omega_t} d(x_s, x_t)^p\, d\gamma(x_s, x_t) \right)^{1/p}
# $$
# 
# hay viết gọn:
# 
# $$
# W_p(\mu_s, \mu_t) = \inf_{\gamma \in \Pi} \left( \mathbb{E}_{x_s \sim \mu_s, x_t \sim \mu_t}[d(x_s, x_t)^p] \right)^{1/p}
# $$
# 
# trong đó $d(x_s, x_t)$ là một hàm khoảng cách, và hàm chi phí tương ứng là $c(x_s, x_t) = d(x_s, x_t)^p$.
# 
# Khoảng cách Wasserstein còn được biết đến trong cộng đồng thị giác máy tính với cái tên **Earth Mover Distance (EMD)** và nó định nghĩa một metric trên không gian các phân phối xác suất khả tích bậc hai.
# 
# ---
# 
# $$
# \textbf{Chọn hàm chi phí cụ thể}
# $$
# 
# Trong phần còn lại của bài viết, chúng tôi chọn khoảng cách Euclidean bình phương làm hàm chi phí:
# 
# $$
# c(x, y) = \|x - y\|_2^2
# $$
# 
# Do đó, chúng tôi đánh giá khoảng cách giữa các phân phối xác suất theo khoảng cách Wasserstein bậc hai $W_2^2$ liên kết với khoảng cách Euclidean.
# 
# **Lý do chọn lựa:** vì nó cho kết quả thực nghiệm tốt nhất trung bình (như trình bày trong phụ lục). Tuy nhiên, các hàm chi phí khác có thể phù hợp hơn tùy theo loại dữ liệu và bài toán cụ thể — phần này được thảo luận kỹ hơn ở Mục 3.4.
# 

# In[17]:


from IPython.display import display, Markdown

display(Markdown(r"""
## 3. Vận chuyển tối ưu rời rạc có điều chỉnh

Phần này bàn về bài toán vận chuyển tối ưu trong bài toán thích nghi miền (*domain adaptation*). Ở phần đầu, chúng tôi giới thiệu bài toán tối ưu OT trên các phân phối thực nghiệm rời rạc. Sau đó, chúng tôi thảo luận một biến thể có điều chỉnh (*regularized*) của bài toán vận chuyển tối ưu rời rạc này. Cuối cùng, chúng tôi đề cập đến cách sử dụng kết hợp xác suất thu được để ánh xạ các mẫu từ miền nguồn sang miền đích.

### 3.1 Vận chuyển tối ưu rời rạc

Khi $\mu_s$ và $\mu_t$ chỉ có thể truy cập được thông qua các mẫu rời rạc, các phân phối thực nghiệm tương ứng có thể được viết như sau:

$$
\mu_s = \sum_{i=1}^{n_s} p^s_i \, \delta(x^s_i), \quad
\mu_t = \sum_{i=1}^{n_t} p^t_i \, \delta(x^t_i)
$$

trong đó $\delta(x)$ là hàm Dirac tại vị trí $x \in \mathbb{R}^d$. $p^s_i$ và $p^t_i$ là các khối xác suất thuộc về simplex:

$$
\sum_i p^s_i = 1, \quad \sum_i p^t_i = 1
$$

Ta ký hiệu $\mathcal{B}$ là tập hợp các ma trận kết hợp xác suất giữa hai phân phối:

$$
\mathcal{B} = \left\{ \gamma \in \mathbb{R}_+^{n_s \times n_t} \,\middle|\, \gamma \cdot \mathbf{1}_{n_t} = \mu_s,\ \gamma^T \cdot \mathbf{1}_{n_s} = \mu_t \right\}
$$

trong đó $\mathbf{1}_d$ là vector $d$ chiều toàn số 1.

Bài toán vận chuyển tối ưu rời rạc theo công thức Kantorovich:

$$
\gamma_0 = \arg\min_{\gamma \in \mathcal{B}} \langle \gamma, C \rangle_F
$$

trong đó $\langle \cdot, \cdot \rangle_F$ là tích Frobenius, và $C \in \mathbb{R}_+^{n_s \times n_t}$ là ma trận chi phí:

$$
C(i, j) = \|x^s_i - x^t_j\|^2
$$

Trong trường hợp đặc biệt khi $n_s = n_t = n$ và $p^s_i = p^t_j = \frac{1}{n}$, ma trận tối ưu $\gamma_0$ là một ma trận hoán vị, và bài toán vận chuyển tối ưu trở thành bài toán gán (*optimal assignment*).

Trong trường hợp tổng quát, $\gamma_0$ là ma trận thưa (sparse matrix) với nhiều nhất $n_s + n_t - 1$ phần tử khác 0, tương ứng với hạng của các ràng buộc tuyến tính.

Bài toán trên là một chương trình tuyến tính và có thể được giải bằng các thuật toán như:

- Simplex
- Hungarian
- Thuật toán đường đi ngắn liên tiếp
- Thuật toán thư giãn

Độ phức tạp tính toán tốt nhất hiện tại là:

$$
\mathcal{O}((n_s + n_t) \cdot n_s \cdot n_t \cdot \log(n_s + n_t))
$$

Điều này làm cho bài toán khó áp dụng cho tập dữ liệu lớn. Tuy nhiên, phương pháp điều chỉnh do Cuturi đề xuất (trình bày ở phần sau) giúp tính toán kế hoạch vận chuyển rất nhanh.
"""))


# In[19]:


from IPython.display import display, Markdown

display(Markdown(r"""
### 3.2 Vận chuyển tối ưu có điều chỉnh

Điều chỉnh (*regularization*) là một phương pháp kinh điển được sử dụng để ngăn hiện tượng quá khớp (*overfitting*) khi chỉ có ít mẫu dữ liệu để huấn luyện. Nó cũng có thể được dùng để áp đặt một số tính chất mong muốn lên nghiệm. Trong phần sau, chúng tôi thảo luận một thành phần điều chỉnh mới được giới thiệu cho bài toán vận chuyển tối ưu.

Cuturi [15] đề xuất điều chỉnh biểu thức của bài toán vận chuyển tối ưu bằng entropy của kết hợp xác suất (*probabilistic coupling*). Phiên bản điều chỉnh theo lý thuyết thông tin (*information-theoretic regularization*) của vận chuyển tối ưu, ký hiệu là $\gamma^{\lambda}_0$, là nghiệm của bài toán tối ưu sau:

$$
\gamma^{\lambda}_0 = \arg\min_{\gamma \in \mathcal{B}} \langle \gamma, C \rangle_F + \lambda \Omega_s(\gamma)
$$

trong đó $\Omega_s(\gamma) = \sum_{i,j} \gamma(i,j) \log \gamma(i,j)$ tính negentropy của $\gamma$. Trực giác đằng sau dạng điều chỉnh này như sau: vì phần lớn các phần tử của $\gamma_0$ sẽ bằng 0 với xác suất cao, ta có thể tìm một phiên bản "mượt" hơn của kế hoạch vận chuyển, từ đó làm giảm độ thưa (*sparsity*) của nó, bằng cách tăng entropy. Kết quả là, vận chuyển tối ưu $\gamma^{\lambda}_0$ sẽ có sự kết hợp (*coupling*) dày đặc hơn giữa các phân phối.

$\Omega_s(\cdot)$ cũng có thể được hiểu như là độ lệch Kullback-Leibler (KL divergence) giữa phân phối xác suất kết hợp $\gamma$ và phân phối xác suất kết hợp đều $\gamma_u(i, j) = \frac{1}{n_s \cdot n_t}$. Thật vậy, khi khai triển $KL(\gamma || \gamma_u)$, ta có:

$$
KL(\gamma || \gamma_u) = \log(n_s \cdot n_t) + \sum_{i,j} \gamma(i,j) \log \gamma(i,j)
$$

Trong đó, hạng đầu tiên là một hằng số theo $\gamma$, vì vậy ta có thể sử dụng $KL(\gamma || \gamma_u)$ hoặc $\Omega_s(\gamma)$ trong phương trình (9) là tương đương.

Do đó, khi hệ số $\lambda$ điều chỉnh theo entropy tăng lên, độ thưa của $\gamma^{\lambda}_0$ sẽ giảm xuống và các điểm nguồn có xu hướng phân phối khối xác suất của mình đến nhiều điểm đích hơn. Khi $\lambda$ trở nên rất lớn ($\lambda \to \infty$), nghiệm OT của phương trình (9) hội tụ về:

$$
\gamma^{\lambda}_0(i,j) \to \frac{1}{n_s \cdot n_t}, \quad \forall i,j
$$

Một điểm hấp dẫn khác của dạng điều chỉnh vận chuyển tối ưu trong phương trình (9) là có thể suy ra một thuật toán tính toán hiệu quả dựa trên phương pháp co dãn ma trận của Sinkhorn-Knopp [31]. Thuật toán hiệu quả này cũng sẽ là yếu tố then chốt trong phương pháp được trình bày ở Mục 4.
"""))


# In[20]:


from IPython.display import display, Markdown

display(Markdown(r"""
### 3.3 Ánh xạ mẫu dựa trên vận chuyển tối ưu (OT)

Trong bối cảnh thích nghi miền (*domain adaptation*), một khi ta đã tính toán được kết hợp xác suất $\gamma_0$, các mẫu từ miền nguồn cần được vận chuyển sang miền đích. Để làm điều này, người ta có thể nội suy giữa hai phân phối $\mu_s$ và $\mu_t$ theo đường địa cực (*geodesic*) của metric Wasserstein [49, Chương 7], được tham số hóa bởi $t \in [0, 1]$. Điều này định nghĩa một phân phối mới $\hat{\mu}$ sao cho:

$$
\hat{\mu} = \arg\min_{\mu} (1 - t) \cdot W_2^2(\mu_s, \mu) + t \cdot W_2^2(\mu_t, \mu)
$$

Theo sách của Villani, người ta có thể chứng minh rằng với chi phí là bình phương chuẩn $\ell_2$, phân phối này trở thành:

$$
\hat{\mu} = \sum_{i,j} \gamma_0(i, j) \delta_{(1 - t) x_s^i + t x_t^j}
$$

Vì mục tiêu của chúng ta là vận chuyển các mẫu nguồn sang phân phối đích, nên trường hợp quan trọng là $t = 1$. Với giá trị $t$ này, phân phối mới $\hat{\mu}$ có cùng hỗ trợ (*support*) với $\mu_t$, vì phương trình (11) rút gọn thành:

$$
\hat{\mu} = \sum_{j} \hat{p}_t^j \delta_{x_t^j}
$$

với:

$$
\hat{p}_t^j = \sum_{i} \gamma_0(i, j)
$$

Các trọng số $\hat{p}_t^j$ có thể được hiểu là tổng khối xác suất đến từ tất cả các mẫu nguồn $\{x_s^i\}$ được chuyển đến mẫu $x_t^j$. Một cách khác, $\gamma_0(i, j)$ cũng cho biết bao nhiêu xác suất từ mẫu $x_s^i$ được chuyển đến $x_t^j$.

Ta có thể khai thác thông tin này để tính toán một phép biến đổi (*transformation*) cho các mẫu nguồn. Phép biến đổi này có thể được biểu diễn thuận tiện theo các mẫu đích như sau, gọi là ánh xạ barycentric:

$$
x_s^{c_i} = \arg\min_{x \in \mathbb{R}^d} \sum_{j} \gamma_0(i, j) \cdot c(x, x_t^j)
$$

trong đó $x_s^i$ là một mẫu nguồn cho trước và $x_s^{c_i}$ là ảnh của nó. Khi hàm chi phí là bình phương chuẩn $\ell_2$, barycenter này trở thành trung bình có trọng số và mẫu sẽ được ánh xạ vào bao lồi (*convex hull*) của các mẫu đích. Với tất cả mẫu nguồn, ánh xạ barycentric có thể được biểu diễn bằng công thức:

$$
\hat{X}_s = T_{\gamma_0}(X_s) = \text{diag}(\gamma_0 \mathbf{1}_{n_t})^{-1} \cdot \gamma_0 \cdot X_t
$$

Phép ánh xạ ngược từ miền đích sang miền nguồn cũng có thể được tính dễ dàng từ $\gamma_0^t$ (chuyển vị của $\gamma_0$). Điều thú vị là, theo [17, Eq. 8], người ta có thể chứng minh rằng phép biến đổi này là xấp xỉ bậc một của các barycenter Wasserstein thực sự giữa các phân phối đích.

Cũng cần lưu ý rằng khi các marginal $\mu_s$ và $\mu_t$ là phân phối đều (*uniform*), ta có thể rút gọn ánh xạ barycentric thành biểu thức tuyến tính:

$$
\hat{X}_s = n_s \cdot \gamma_0 \cdot X_t \quad \text{và} \quad \hat{X}_t = n_t \cdot \gamma_0^t \cdot X_s
$$

áp dụng lần lượt cho mẫu nguồn và mẫu đích. Cuối cùng, lưu ý rằng nếu:

$$
\gamma_0(i, j) = \frac{1}{n_s \cdot n_t}, \quad \forall i, j
$$

thì mỗi điểm nguồn được vận chuyển sẽ hội tụ về trung tâm khối (*center of mass*) của phân phối đích mà nó tương tác.
"""))


# In[21]:


from IPython.display import display, Markdown

display(Markdown(r"""
### 3.4 Thảo luận về vận chuyển tối ưu trong thích nghi miền

Chúng tôi thảo luận ở đây về các yêu cầu và điều kiện áp dụng của phương pháp được đề xuất.

#### Đảm bảo khôi phục đúng phép biến đổi.
Mục tiêu của chúng tôi trong việc đạt được thích nghi miền là phát hiện ra phép biến đổi đã xảy ra giữa phân phối nguồn và đích. Mặc dù các phép biến đổi mà một mô hình OT có thể khôi phục là rất rộng, chúng tôi cung cấp một chứng minh rằng, với một số phép biến đổi affine đơn giản giữa các phân phối rời rạc, lời giải OT của chúng tôi có thể ánh xạ chính xác các mẫu nguồn và đích.

**Định lý 3.1**:
Gọi $\mu_s$ và $\mu_t$ là hai phân phối rời rạc với $n$ điểm Dirac như đã định nghĩa trong Phương trình (6). Nếu các điều kiện sau thỏa mãn:

- Các mẫu nguồn trong $\mu_s$ là $x_s^i \in \mathbb{R}^d$, $\forall i \in \{1, \dots, n\}$ sao cho $x_s^i \neq x_s^j$ nếu $i \neq j$.
- Tất cả trọng số trong phân phối nguồn và đích đều bằng $1/n$.
- Các mẫu đích được định nghĩa là $x_t^i = A x_s^i + b$, tức là phép biến đổi affine của các mẫu nguồn.
- $b \in \mathbb{R}^d$ và $A \in \mathbb{S}^+$ là một ma trận xác định dương (positive definite).

Hàm chi phí là:
$$
c(x_s, x_t) = \| x_s - x_t \|_2^2
$$

thì lời giải $T_0$ của bài toán vận chuyển tối ưu (8) thỏa mãn:
$$
T_0(x_s^i) = A x_s^i + b = x_t^i, \quad \forall i \in \{1, \dots, n\}
$$

Trong trường hợp này, ta khôi phục được chính xác phép biến đổi affine trên các mẫu rời rạc, điều này có nghĩa là thông tin nhãn được bảo toàn hoàn toàn trong quá trình vận chuyển. Do đó, ta có thể huấn luyện một bộ phân loại trên các mẫu đã ánh xạ mà không bị mất khả năng tổng quát hóa (*generalization loss*). Chứng minh đơn giản được trình bày trong phần phụ lục.

#### Lựa chọn hàm chi phí.
Trong nghiên cứu này, chúng tôi chủ yếu sử dụng hàm chi phí dựa trên chuẩn $\ell_2$. Giờ đây ta sẽ thảo luận ảnh hưởng khi sử dụng một hàm chi phí khác trong khung lý thuyết của chúng tôi. Rất nhiều khoảng cách dựa trên chuẩn đã được nghiên cứu bởi các nhà toán học [49, trang 972]. Các loại metric khác cũng có thể được xét đến, ví dụ như khoảng cách Riemann trên đa tạp [49, Phần II], hoặc metric được học [16]. Các hàm chi phí lõm (*concave*) cũng đặc biệt hữu ích trong các bài toán thực tế [21].

Mỗi hàm chi phí khác nhau sẽ dẫn đến một sơ đồ vận chuyển khác nhau (OT plan $\gamma_0$), nhưng bản thân chi phí không ảnh hưởng đến bài toán tối ưu OT, nghĩa là bộ giải (*solver*) độc lập với hàm chi phí. Tuy nhiên, vì $c(\cdot, \cdot)$ định nghĩa geodesic Wasserstein, nên phép nội suy giữa các miền trong Phương trình (10) sẽ dẫn đến một quỹ đạo khác (có thể không duy nhất). Phương trình (11), tương ứng với chi phí $\ell_2$ bình phương, sẽ không còn đúng nữa.

Tuy nhiên, lời giải của Phương trình (10) với $t = 1$ không phụ thuộc vào hàm chi phí $c$, và ta vẫn có thể sử dụng ánh xạ barycentric được đề xuất trong (13). Ví dụ, nếu hàm chi phí dựa trên chuẩn $\ell_1$, các mẫu được vận chuyển sẽ được ước lượng bằng trung vị có trọng số theo từng thành phần (*component-wise weighted median*). Đáng tiếc là, với các hàm chi phí phức tạp hơn, ánh xạ barycentric sẽ khó tính toán hơn.
"""))


# In[ ]:


from IPython.display import display, Markdown

display(Markdown(r"""
### 4. CHINH QUY PHAN LOAI CHO DOMAIN ADAPTATION

Trong phần này, chúng tôi khảo sát các điều khoản chính quy giúp bảo toàn thông tin nhãn và lân cận mẫu trong quá trình vận chuyển. Cuối cùng, chúng tôi thảo luận trường hợp bán giám sát và chỉ ra rằng thông tin nhãn trong miền đích có thể được tích hợp hiệu quả vào mô hình đề xuất.

#### 4.1 Chinh quy transport bằng nhãn lớp
Optimal transport như đã trình bày trong phần trước không sử dụng thông tin lớp. Tuy nhiên, mặc dù mục tiêu của chúng tôi là domain adaptation không giám sát, các nhãn lớp vẫn có sẵn trong miền nguồn. Thông tin này thường chỉ được sử dụng trong giai đoạn học hàm quyết định, diễn ra sau bước thích nghi. Đề xuất của chúng tôi là tận dụng thông tin nhãn để ước lượng một phép vận chuyển tốt hơn. Cụ thể, chúng tôi muốn phạt các phép ghép nối (*coupling*) khớp các mẫu nguồn với nhãn khác nhau vào cùng một mẫu trong miền đích.

Để làm điều đó, chúng tôi đề xuất thêm một hạng tử mới vào bài toán optimal transport có chinh quy, dẫn đến bài toán tối ưu sau:
$$
\min_{\gamma \in \mathcal{B}} \langle \gamma, C \rangle_F + \lambda \Omega_s(\gamma) + \eta \Omega_c(\gamma), \quad (\text{16})
$$
với $\eta \geq 0$ và $\Omega_c(\cdot)$ là hạng tử chinh quy dựa trên nhãn lớp.

Trong công trình này, chúng tôi đề xuất và nghiên cứu hai lựa chọn cho $\Omega_c(\cdot)$. Lựa chọn đầu tiên dựa trên tính thưa nhóm (*group sparsity*), khuyến khích một phép ghép xác suất $\gamma^0$ trong đó một mẫu đích chỉ nhận khối lượng từ các mẫu nguồn có cùng nhãn. Lựa chọn thứ hai dựa trên chinh quy đồ thị Laplacian, nhằm thúc đẩy một cấu trúc trơn và theo lớp trong các mẫu nguồn sau khi được vận chuyển.

#### 4.1.1 Chinh quy bằng tính thưa nhóm (Group-sparsity)
Với hạng tử chinh quy đầu tiên này, mục tiêu của chúng tôi là khai thác thông tin nhãn trong quá trình tính optimal transport. Giả sử tất cả các mẫu trong miền nguồn đều có nhãn. Trực giác chính là chúng tôi muốn mỗi mẫu trong miền đích chỉ nhận khối lượng từ các mẫu nguồn cùng nhãn. Do đó, chúng tôi kỳ vọng rằng một mẫu đích sẽ chỉ được dùng để biểu diễn các mẫu nguồn cùng lớp như định nghĩa trong Phương trình (14).

Hành vi này có thể được áp đặt bằng cách dùng một hàm phạt có tính thưa theo nhóm trên các cột của $\gamma$.

Phương pháp này đã được giới thiệu trong nghiên cứu sơ bộ của chúng tôi [14]. Trong bài báo đó, chúng tôi đề xuất một hạng tử chinh quy $p - 1$ với $p < 1$ (chủ yếu vì lý do thuật toán). Khi áp dụng kỹ thuật majoration-minimization cho chuẩn $p - 1$, bài toán có thể được đưa về dạng (9) và giải bằng thuật toán Sinkhorn-Knopp hiệu quả tại mỗi vòng lặp. Tuy nhiên, vì chuẩn $p - 1$ là không lồi nên thuật toán chỉ đảm bảo hội tụ đến điểm dừng cục bộ.

Trong bài báo này, chúng tôi giữ lại tính lồi của bài toán gốc và sử dụng hạng tử chinh quy convex $1 - 2$. Hạng tử này được định nghĩa như sau:
$$
\Omega_c(\gamma) = \sum_j \sum_{cl} \| \gamma(I_{cl}, j) \|_2, \quad (\text{17})
$$
Trong đó $\| \cdot \|_2$ là chuẩn $\ell_2$ và $I_{cl}$ là tập các chỉ số dòng trong $\gamma$ tương ứng với các mẫu nguồn thuộc lớp $cl$. Do đó, $\gamma(I_{cl}, j)$ là một vector chứa các hệ số của cột thứ $j$ trong $\gamma$ liên quan đến lớp $cl$. Vì cột $j$ trong $\gamma$ tương ứng với mẫu đích thứ $j$, hạng tử này sẽ tạo ra một biểu diễn thưa theo nhóm như mong muốn cho mỗi mẫu đích.

Một trong những lợi ích chính là bài toán trở thành bài toán lồi, cho phép sử dụng một thuật toán tối ưu hiệu quả sẽ được trình bày trong Phần 5.

Lý tưởng mà nói, với hạng tử chinh quy này, chúng tôi kỳ vọng rằng khối lượng tương ứng với mỗi nhóm nhãn sẽ khớp giữa mẫu nguồn và đích một cách riêng biệt. Do đó, để domain adaptation có nghiệm hợp lý, phân phối nhãn cần được bảo toàn giữa miền nguồn và đích, tức là phải có:
$$
P_s(y) = P_t(y)
$$
Giả thiết này là giả thiết kinh điển trong lĩnh vực học máy, và là một yêu cầu nhẹ, vì trên thực tế, những sai lệch nhỏ về tỷ lệ cũng không ngăn phương pháp hoạt động tốt (xem tham khảo [48] cho kết quả thực nghiệm về vấn đề này).
"""))


# 

# ### 4.1.2 Laplacian Regularization – Tóm tắt lý thuyết
# 
# **Mục tiêu**:  
# Bảo toàn cấu trúc nội tại của dữ liệu trong không gian nguồn sau khi thực hiện phép vận chuyển tối ưu, bằng cách sử dụng đồ thị tương đồng (*similarity graph*) để mã hóa mối quan hệ giữa các mẫu.
# 
# ---
# 
# #### 1. Ý tưởng chính
# 
# - Các mẫu gần nhau trong không gian nguồn thì cũng nên gần nhau sau khi vận chuyển.
# - Sử dụng ma trận tương đồng $$ S_s $$ để định lượng độ giống nhau giữa các cặp mẫu nguồn.
# - Vận chuyển mẫu nguồn $$ \hat{x}_s^i $$ được tính từ ma trận vận chuyển $$ \gamma $$ qua công thức (14).
# 
# ---
# 
# #### 2. Hàm regularization dựa trên Laplacian
# 
# **Dạng tổng quát** (với phân phối bất kỳ):
# 
# $$
# \Omega_c(\gamma) = \frac{1}{N_s^2} \sum_{i,j} S_s(i,j) \| \hat{x}_s^i - \hat{x}_s^j \|_2^2
# $$
# 
# Trong đó:
# 
# - $ \hat{x}_s^i $: Mẫu nguồn được vận chuyển.
# - $ S_s(i,j) $: Mức độ tương đồng giữa mẫu nguồn thứ $ i $ và $ j $.
# - $ S_s(i,j) = 0 $ nếu $ y_s^i \neq y_s^j $, tức là chỉ giữ lại cấu trúc trong từng lớp (*intra-class*).
# 
# **Dạng ma trận** (giả định phân phối đều – *uniform marginals*):
# 
# $$
# \Omega_c(\gamma) = \text{Tr}(X_t^\top \gamma^\top L_s \gamma X_t)
# $$
# 
# Với:
# 
# $$
# L_s = \text{diag}(S_s \mathbf{1}) - S_s
# $$
# 
# : Ma trận Laplacian của đồ thị tương đồng trong domain nguồn.
# 
# ---
# 
# #### 3. Trường hợp có thông tin tương đồng trong target domain
# 
# Nếu có ma trận tương đồng $ S_t $ trong domain đích, ta có thể kết hợp cả hai domain vào một regularizer đối xứng:
# 
# $$
# \Omega_c(\gamma) = (1 - \alpha) \text{Tr}(X_t^\top \gamma^\top L_s \gamma X_t) + \alpha \text{Tr}(X_s^\top \gamma L_t \gamma^\top X_s)
# $$
# 
# Trong đó:
# 
# $$
# L_t = \text{diag}(S_t \mathbf{1}) - S_t
# $$
# 
# : Ma trận Laplacian trong domain đích.
# 
# - $$ 0 \leq \alpha \leq 1 $$: Tham số điều chỉnh giữa domain nguồn và đích.
# 
# **Lưu ý**: Không thể sparsify $$ S_t $$ theo nhãn vì nhãn của target domain thường không có.
# 
# ---
# 
# #### 4. Ghi chú
# 
# - Regularizer này là hàm bậc hai theo $$ \gamma $$ → có thể tối ưu bằng các phương pháp gradient hoặc quy hoạch lồi.
# - Gần với ý tưởng trong [20], nhưng thay vì tập trung vào độ lệch (*displacement*), bài báo này tập trung vào việc duy trì cấu trúc lớp sau vận chuyển.
# 

# ### 4.2 Regularization cho bài toán thích nghi domain bán giám sát (semi-supervised)
# 
# Trong *semi-supervised domain adaptation*, ta giả định rằng chỉ có một vài mẫu được gán nhãn trong *target domain* [50].  
# Dù chỉ là một lượng nhỏ, thông tin nhãn này vẫn rất quan trọng và có thể được tận dụng thông qua một hàm regularization mới, tích hợp vào hàm tối ưu *optimal transport*.
# 
# ---
# 
# #### **Mục tiêu của regularization**
# 
# Đảm bảo rằng:
# 
# - Mỗi mẫu trong *target domain* chỉ nên được ghép nối (*matched*) với mẫu trong *source domain* có cùng nhãn.
# 
# ---
# 
# #### **Biểu thức toán học của regularizer**
# 
# $$
# \Omega_{\text{semi}}(\gamma) = \langle \gamma, M \rangle \tag{21}
# $$
# 
# Trong đó:
# 
# - $\gamma$: Ma trận vận chuyển.
# - $M$: Ma trận chi phí kích thước $n_s \times n_t$.
# 
# Với:
# 
# $$
# M(i,j) =
# \begin{cases}
# 0, & \text{nếu } y_s^i = y_t^j \text{ (hoặc $j$ là mẫu chưa có nhãn)} \\
# +\infty, & \text{nếu } y_s^i \ne y_t^j
# \end{cases}
# $$
# 
# ➡️ Khi đó, hàm regularization này tương đương với **cấm các phép ghép nối giữa các lớp khác nhau** trong quá trình vận chuyển.
# 
# ---
# 
# #### **Ý nghĩa**
# 
# - Hàm này **không có tham số điều chỉnh** → dễ dùng.
# - Có thể hiểu là **điều chỉnh lại hàm chi phí ban đầu** $C$ bằng cách cộng thêm chi phí vô hạn cho các cặp không cùng lớp, tức là:
# 
# > “Không cho phép vận chuyển từ *source* sang *target* nếu nhãn không khớp.”
# 
# ---
# 
# #### **Phiên bản mượt hơn (*smooth version*)**
# 
# - Có thể thay thế chi phí vô hạn bằng **xác suất mềm** dựa trên mức độ tin cậy rằng một mẫu $x_t^j$ thuộc về nhãn $y_t^j$.
# - Tuy nhiên, bài báo này **không đi sâu** vào phiên bản smooth này.
# 
# ---
# 
# #### **Mở rộng với Laplacian regularization**
# 
# Chiến lược Laplacian (Phương trình 20) cũng có thể được điều chỉnh để tận dụng thông tin nhãn trong *target domain*,  
# thông qua việc thiết kế lại ma trận tương đồng $S_t$ (dựa trên **nhãn** thay vì chỉ khoảng cách).
# 

# ### 5. Thuật toán Gradient Có Điều Kiện Tổng Quát (GCG) để giải bài toán Vận chuyển Tối ưu có Regularization
# 
# Trong phần này, chúng tôi trình bày một thuật toán hiệu quả để giải bài toán tối ưu dạng (16), có thể áp dụng cho bất kỳ hàm regularization nào đã đề xuất trước đó.
# 
# ---
# 
# #### **Vấn đề tồn tại nghiệm**
# 
# - Các hàm regularizer trong phương trình (17) và (18) là liên tục, nên hàm mục tiêu tổng thể cũng liên tục.
# - Tập ràng buộc $B$ là tập lồi, đóng và bị chặn (compact) trong không gian $\mathbb{R}^d$ ⇒ hàm mục tiêu đạt giá trị nhỏ nhất trên $B$.
# - Nếu regularizer là **hàm lồi nghiêm ngặt**, nghiệm tối ưu là duy nhất.  
#   Ví dụ: regularizer Laplacian trong phương trình (18).
# 
# ---
# 
# #### **Thuật toán giải: Conditional Gradient (CG)**
# 
# - Ferradans et al. [20] sử dụng thuật toán Gradient có điều kiện (CG) để giải bài toán OT có regularizer Laplacian.
# - CG đảm bảo mỗi bước lặp tạo ra một kế hoạch vận chuyển hợp lệ $\gamma \in B$.
# 
# ✅ Mỗi bước CG thực hiện:
# 
# - Tuyến tính hóa hàm mục tiêu $\Rightarrow$ giải một bài toán quy hoạch tuyến tính (LP):
# 
#   > $$ \min_{\gamma \in B} \langle \gamma, \nabla f(\gamma_k) \rangle $$
# 
# ❗ Tuy nhiên:
# 
# - Số biến của LP là $n_s \times n_t$, rất lớn → khó giải ngay cả với solver mạnh như **CPLEX**, **MOSEK**.
# 
# ---
# 
# #### **Giải pháp: Generalized Conditional Gradient (GCG)**
# 
# - Mục tiêu: xây dựng thuật toán dễ mở rộng hơn CG.
# - Ý tưởng: **chỉ tuyến tính hóa phần khả vi** $f(\gamma)$ của hàm mục tiêu, giữ lại $g(\gamma)$ để xử lý riêng.
# 
# ---
# 
# #### **Bài toán tổng quát của GCG**
# 
# Tối ưu dạng:
# 
# $$
# \min_{\gamma \in B} f(\gamma) + g(\gamma) \tag{22}
# $$
# 
# Trong đó:
# 
# - $f(\gamma)$: hàm khả vi (có thể không lồi),
# - $g(\gamma)$: hàm lồi (có thể không khả vi),
# - $B$: tập lồi, compact trong $\mathbb{R}^n$.
# 
# 🔁 **Khác biệt với CG**:
# 
# - CG tuyến tính hóa cả $f + g$,
# - GCG chỉ tuyến tính hóa $f(\gamma)$, giữ nguyên $g(\gamma)$ nếu dễ tối ưu.
# 
# ---
# 
# #### **Thuật toán GCG – Mô tả**
# 
# **Algorithm 1: Generalized Conditional Gradient**
# 
# 1. **Khởi tạo:**  
#    Đặt $k = 0$, chọn $\gamma_0 \in B$.
# 
# 2. **Lặp đến hội tụ:**
# 
#    - **Bước 1:** Tính gradient $G \in \nabla f(\gamma_k)$  
#      Giải:
# 
#      $$
#      \gamma^* = \arg\min_{\gamma \in B} \langle \gamma, G \rangle + g(\gamma)
#      $$
# 
#    - **Bước 2:** Tìm bước nhảy tối ưu:
# 
#      $$
#      \alpha_k = \arg\min_{0 \le \alpha \le 1} f(\gamma_k + \alpha \Delta \gamma) + g(\gamma_k + \alpha \Delta \gamma)
#      $$
# 
#      với $\Delta \gamma = \gamma^* - \gamma_k$.
# 
#    - **Bước 3:** Cập nhật:
# 
#      $$
#      \gamma_{k+1} = \gamma_k + \alpha_k \Delta \gamma, \quad k \leftarrow k+1
#      $$
# 
# ---
# 
# #### **Áp dụng GCG cho bài toán Optimal Transport**
# 
# Ta đặt:
# 
# - $f(\gamma) = \langle \gamma, C \rangle + \eta \, \Omega_c(\gamma)$  
# - $g(\gamma) = \lambda \, \Omega_s(\gamma)$
# 
# Giả sử $\Omega_c(\gamma)$ khả vi, thì bước 1 của GCG trở thành:
# 
# $$
# \gamma^* = \arg\min_{\gamma \in B} \langle \gamma, C + \eta \nabla \Omega_c(\gamma_k) \rangle + \lambda \, \Omega_s(\gamma)
# $$
# 
# 📌 Đây là một bài toán vận chuyển tối ưu có entropy regularization, có thể giải hiệu quả bằng **Sinkhorn-Knopp**.
# 
# ---
# 
# #### **Tính khả vi của regularizer**
# 
# - **Laplacian**: luôn khả vi ⇒ không vấn đề.
# - **Group-Lasso**: không khả vi tại điểm 0, tức khi $\gamma(I_{\text{cl}}, j) = 0$.
# 
# **Nhưng:** Nếu khởi tạo $\gamma_0$ sao cho không có nhóm nào bằng 0, thì các bước lặp vẫn nằm trong vùng khả vi (nhờ tính chất Sinkhorn) ⇒ GCG vẫn dùng được với group-lasso.
# 
# ---
# 

# In[22]:


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import normalize
from scipy.spatial.distance import cdist
from scipy.stats import entropy
from sklearn.metrics import pairwise_distances
from sklearn.cluster import KMeans

def js_divergence(p, q):
    """Compute Jensen-Shannon divergence between two distributions"""
    p = np.asarray(p)
    q = np.asarray(q)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return 0.5 * (entropy(p, m) + entropy(q, m))

def generate_two_moons_data(n_samples=1000, noise=0.1):
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)
    # Split into source and target domain
    X_source, y_source = X[:n_samples//2], y[:n_samples//2]
    X_target, y_target = X[n_samples//2:], y[n_samples//2:]
    return X_source, y_source, X_target, y_target

def compute_class_centers(X, y):
    centers = []
    for cls in np.unique(y):
        centers.append(X[y == cls].mean(axis=0))
    return np.array(centers)

def softmax(x, temperature=1.0):
    x = x / temperature
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=-1, keepdims=True)

def compute_relation_vector(X, centers, temperature=0.1):
    """Create probability vector R(x) for each sample"""
    dists = pairwise_distances(X, centers)
    similarities = -dists  # convert distance to similarity
    return softmax(similarities, temperature)

def compute_cost_matrix(Rs, Rt, mode='js'):
    C = np.zeros((len(Rs), len(Rt)))
    for i in range(len(Rs)):
        for j in range(len(Rt)):
            if mode == 'js':
                C[i, j] = js_divergence(Rs[i], Rt[j])
            elif mode == 'l1':
                C[i, j] = np.sum(np.abs(Rs[i] - Rt[j]))
            elif mode == 'l2':
                C[i, j] = np.linalg.norm(Rs[i] - Rt[j])
    return C

# Generate toy data
X_s, y_s, X_t, y_t = generate_two_moons_data()

# Get keypoints: source centers and 5 labeled target points per class
source_keypoints = compute_class_centers(X_s, y_s)

idx_target_labeled = np.concatenate([np.where(y_t == c)[0][:5] for c in np.unique(y_t)])
target_keypoints = X_t[idx_target_labeled]
target_labels = y_t[idx_target_labeled]

# Compute relation vectors (R(x)) for each keypoint
Rs = compute_relation_vector(source_keypoints, source_keypoints)
Rt = compute_relation_vector(target_keypoints, source_keypoints)

# Compute cost matrix (e.g., JS-divergence)
C_js = compute_cost_matrix(Rs, Rt, mode='js')

# Simple visualization of keypoint matching based on minimum cost
matching = np.argmin(C_js, axis=0)

plt.figure(figsize=(8, 4))
plt.scatter(X_s[:, 0], X_s[:, 1], c=y_s, alpha=0.3, label='Source')
plt.scatter(X_t[:, 0], X_t[:, 1], c=y_t, alpha=0.3, label='Target')
plt.scatter(source_keypoints[:, 0], source_keypoints[:, 1], c='blue', marker='x', s=100, label='Source Keypoints')
plt.scatter(target_keypoints[:, 0], target_keypoints[:, 1], c='red', marker='x', s=100, label='Target Keypoints')

for j, i in enumerate(matching):
    plt.plot([target_keypoints[j, 0], source_keypoints[i, 0]],
             [target_keypoints[j, 1], source_keypoints[i, 1]], 'g--')

plt.legend()
plt.title('Toy Matching using KPG-RL with JS Divergence')
plt.grid(True)
plt.show()


# In[23]:



# In[25]:


import numpy as np
from sklearn.datasets import make_moons
from scipy.spatial.distance import cdist
from scipy.optimize import linprog
from scipy.special import softmax
from scipy.spatial.distance import jensenshannon

# 1. Tạo toy data: two moons
X, _ = make_moons(n_samples=100, noise=0.05)
Y = X.copy()
Y[:, 0] += 0.5  # Dịch nhẹ để tạo domain khác

n = X.shape[0]
m = Y.shape[0]

# 2. Tạo distribution p, q
p = np.ones(n) / n
q = np.ones(m) / m

# 3. Chọn keypoints (chọn 3 điểm)
I = [0, 20, 40]  # index keypoint bên X
J = [0, 20, 40]  # index keypoint bên Y
K = list(zip(I, J))

# 4. Xây dựng mask M
def build_mask(n, m, K, I, J):
    M = np.ones((n, m))
    for i in range(n):
        for j in range(m):
            if (i, j) in K:
                continue
            if i in I and (i, j) not in K:
                M[i, j] = 0
            if j in J and (i, j) not in K:
                M[i, j] = 0
    return M

M = build_mask(n, m, K, I, J)

# 5. Giải bài toán Linear Programming để tìm \pi sao cho (M ⊙ \pi) 1 = p, (M ⊙ \pi)^T 1 = q
C = cdist(X, Y)  # cost matrix
c = (C * M).flatten()

A_eq = []
b_eq = []

for i in range(n):
    row = np.zeros(n * m)
    for j in range(m):
        if M[i, j] == 1:
            row[i * m + j] = 1
    A_eq.append(row)
    b_eq.append(p[i])

for j in range(m):
    row = np.zeros(n * m)
    for i in range(n):
        if M[i, j] == 1:
            row[i * m + j] = 1
    A_eq.append(row)
    b_eq.append(q[j])

res = linprog(c, A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=(0, None), method='highs')
π = res.x.reshape((n, m)) if res.success else np.zeros((n, m))

# 6. Tính relation score R^s, R^t (phân phối softmax theo khoảng cách tới keypoints)
keypoints_X = X[I]
keypoints_Y = Y[J]

tau = 0.1 * np.max(cdist(X, keypoints_X))
tau0 = 0.1 * np.max(cdist(Y, keypoints_Y))

epsilon = 1e-12
R_s = softmax(-cdist(X, keypoints_X) / tau, axis=1) + epsilon
R_t = softmax(-cdist(Y, keypoints_Y) / tau0, axis=1) + epsilon
R_s = R_s / R_s.sum(axis=1, keepdims=True)
R_t = R_t / R_t.sum(axis=1, keepdims=True)


# 7. Tính guiding matrix G bằng Jensen-Shannon divergence
G = np.zeros((n, m))
for i in range(n):
    for j in range(m):
        G[i, j] = jensenshannon(R_s[i], R_t[j]) ** 2

# 8. Tính loss KPG: <M ⊙ π, G>
loss_kpg = np.sum((M * π) * G)
print("Loss_KPG:", loss_kpg)


# In[26]:


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import MinMaxScaler

# Tạo dữ liệu
n_samples = 500
noise = 0.1
X_source, y = make_moons(n_samples=n_samples, noise=noise)
theta = np.pi / 6
R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
X_target = X_source @ R.T + np.array([0.5, 0.2])  # Dịch + quay

# Chuẩn hóa
scaler = MinMaxScaler()
X_source = scaler.fit_transform(X_source)
X_target = scaler.fit_transform(X_target)

# Chọn keypoints theo nhãn
keypoint_indices = [np.where(y == i)[0][0] for i in range(2)]  # mỗi lớp chọn 1 điểm
keypoints_source = X_source[keypoint_indices]
keypoints_target = X_target[keypoint_indices]

# Trọng số đều
p = np.ones(len(X_source)) / len(X_source)
q = np.ones(len(X_target)) / len(X_target)

# Hiển thị
plt.figure(figsize=(6, 5))
plt.scatter(*X_source.T, alpha=0.5, label="Source")
plt.scatter(*X_target.T, alpha=0.5, label="Target")
plt.scatter(*keypoints_source.T, c='blue', s=100, edgecolors='k', label="Keypoints Src")
plt.scatter(*keypoints_target.T, c='red', s=100, edgecolors='k', label="Keypoints Tgt")
plt.legend()
plt.title("Two Moons with Keypoints")
plt.show()


# In[27]:


from scipy.spatial.distance import cdist

# Tính guiding matrix G: khoảng cách Euclidean giữa điểm nguồn và đích
G = cdist(X_source, X_target, metric='sqeuclidean')  # (m x n)

# Xây dựng mask matrix M (m x n), mặc định tất cả là 1
M = np.ones_like(G)

# Ép buộc matching đúng keypoints
for src_idx, tgt_idx in zip(keypoint_indices, keypoint_indices):
    M[src_idx, :] = 0
    M[:, tgt_idx] = 0
    M[src_idx, tgt_idx] = 1  # chỉ cho phép cặp keypoint match với nhau


# In[28]:


from scipy.optimize import linprog

m, n = G.shape
C = (G * M).flatten()

# Ràng buộc: hàng tổng = p, cột tổng = q
A_eq = []
b_eq = []

# Hàng tổng = p
for i in range(m):
    row = np.zeros(m * n)
    for j in range(n):
        if M[i, j] > 0:
            row[i * n + j] = 1
    A_eq.append(row)
    b_eq.append(p[i])

# Cột tổng = q
for j in range(n):
    col = np.zeros(m * n)
    for i in range(m):
        if M[i, j] > 0:
            col[i * n + j] = 1
    A_eq.append(col)
    b_eq.append(q[j])

A_eq = np.array(A_eq)
b_eq = np.array(b_eq)

# Bounds: chỉ các phần tử M=1 được phép khác 0
bounds = [(0, None) if M[i, j] > 0 else (0, 0) for i in range(m) for j in range(n)]

# Giải bằng LP
res = linprog(C, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')

if res.success:
    pi_opt = res.x.reshape((m, n))
    print("✅ Transport plan solved successfully!")
else:
    raise RuntimeError("❌ Linear programming failed:", res.message)


# In[29]:


def plot_transport_plan(Xs, Xt, pi, title="Transport Plan", threshold=1e-3):
    plt.figure(figsize=(6, 5))
    plt.scatter(*Xs.T, c='blue', label="Source", alpha=0.5)
    plt.scatter(*Xt.T, c='red', label="Target", alpha=0.5)

    for i in range(pi.shape[0]):
        for j in range(pi.shape[1]):
            if pi[i, j] > threshold:
                plt.plot([Xs[i, 0], Xt[j, 0]], [Xs[i, 1], Xt[j, 1]], 'gray', alpha=pi[i, j]*50)

    plt.legend()
    plt.title(title)
    plt.show()

plot_transport_plan(X_source, X_target, pi_opt, "KPG-RL (Primal) Transport Plan")


# In[ ]:


get_ipython().system('pip install scikit-learn matplotlib scipy torch tqdm')


# In[31]:


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

# Tạo dữ liệu two moons
def generate_two_moons(n_samples=300, noise=0.05, rotate=False):
    X, _ = make_moons(n_samples=n_samples, noise=noise)
    if rotate:
        theta = np.pi / 2  # 90 degrees
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        X = X @ R.T
    X = StandardScaler().fit_transform(X)
    return X

np.random.seed(0)
torch.manual_seed(0)

X_src = generate_two_moons(n_samples=300, noise=0.05)
X_tgt = generate_two_moons(n_samples=300, noise=0.05, rotate=True)

p = np.ones(X_src.shape[0]) / X_src.shape[0]
q = np.ones(X_tgt.shape[0]) / X_tgt.shape[0]


# In[32]:


class MLP(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


# In[33]:


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Convert to torch tensors
x_src = torch.tensor(X_src, dtype=torch.float32).to(device)
x_tgt = torch.tensor(X_tgt, dtype=torch.float32).to(device)
p_torch = torch.tensor(p, dtype=torch.float32).to(device)
q_torch = torch.tensor(q, dtype=torch.float32).to(device)

# Trainable φ, ψ
phi = MLP().to(device)
psi = MLP().to(device)

optimizer = optim.Adam(list(phi.parameters()) + list(psi.parameters()), lr=1e-3)

epsilon = 0.1
G = torch.cdist(x_src, x_tgt).pow(2)  # Cost matrix Gi,j = ||xi - yj||^2
M = torch.ones_like(G)

n_epochs = 1000
batch_size = 128

dataset = TensorDataset(x_src, p_torch)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

for epoch in tqdm(range(n_epochs)):
    for _ in range(1):
        phi_vals = phi(x_src)
        psi_vals = psi(x_tgt)

        phi_broadcast = phi_vals.unsqueeze(1)
        psi_broadcast = psi_vals.unsqueeze(0)

        scores = phi_broadcast + psi_broadcast - G
        scores_clipped = torch.clamp(scores, min=0)

        π_hat = (1 / (2 * epsilon)) * M * scores_clipped * (p_torch.view(-1, 1) * q_torch.view(1, -1))

        obj = (torch.dot(phi_vals, p_torch) +
               torch.dot(psi_vals, q_torch) -
               0.25 / epsilon * torch.sum(M * scores_clipped.pow(2) * (p_torch.view(-1, 1) * q_torch.view(1, -1))))

        loss = -obj
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


# In[35]:


with torch.no_grad():
    phi_vals = phi(x_src)
    psi_vals = psi(x_tgt)

    scores = phi_vals.unsqueeze(1) + psi_vals.unsqueeze(0) - G
    scores_clipped = torch.clamp(scores, min=0)

    π_opt = (1 / (2 * epsilon)) * M * scores_clipped * (p_torch.view(-1, 1) * q_torch.view(1, -1))

    transport_map = π_opt @ x_tgt  # TBP(x)

X_src_np = x_src.cpu().numpy()
X_tgt_np = x_tgt.cpu().numpy()
X_bary_np = transport_map.cpu().numpy()

plt.figure(figsize=(8, 6))
plt.scatter(X_src_np[:, 0], X_src_np[:, 1], label="Source", alpha=0.6)
plt.scatter(X_tgt_np[:, 0], X_tgt_np[:, 1], label="Target", alpha=0.6)
plt.scatter(X_bary_np[:, 0], X_bary_np[:, 1], label="Barycentric Projection", marker='x')
plt.legend()
plt.title("Barycentric Projection of Source to Target")
plt.show()


# In[36]:


import torch
import torch.nn as nn
import torch.autograd as autograd
import torch.optim as optim

# Discriminator for WGAN-GP
class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.model(x)

# Manifold Barycentric Projection Network
class MBPNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def forward(self, x):
        return self.net(x)

# Gradient penalty function for WGAN-GP
def gradient_penalty(D, real_samples, fake_samples):
    alpha = torch.rand(real_samples.size(0), 1).to(real_samples.device)
    alpha = alpha.expand_as(real_samples)
    interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
    d_interpolates = D(interpolates)
    fake = torch.ones_like(d_interpolates).to(real_samples.device)

    gradients = autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.view(gradients.size(0), -1)
    return ((gradients.norm(2, dim=1) - 1) ** 2).mean()

# Training MBP
def train_mbp(mbp_net, D, source_data, target_data, transport_plan, p, q, n_epochs=1000, λ=10.0, β=10.0, batch_size=64):
    device = source_data.device
    n = target_data.size(0)

    opt_mbp = optim.Adam(mbp_net.parameters(), lr=1e-3)
    opt_d = optim.Adam(D.parameters(), lr=1e-3)

    transport_plan = torch.tensor(transport_plan, dtype=torch.float32, device=device)  # Ensure correct device

    for epoch in range(n_epochs):
        perm = torch.randperm(source_data.size(0))

        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            x = source_data[idx]                        # (B, d)
            y = target_data                             # (n, d)
            weights = transport_plan[idx]               # (B, n)

            # Barycentric projection from plan
            bary_proj = (weights @ y) / (weights.sum(1, keepdim=True) + 1e-8)

            # ---- Train Discriminator ----
            fake = mbp_net(x)
            real = y[torch.randint(0, y.size(0), (x.size(0),))]  # Random sample matching batch size

            d_real = D(real)
            d_fake = D(fake)
            gp = gradient_penalty(D, real, fake)

            d_loss = -d_fake.mean() + d_real.mean() + β * gp

            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            # ---- Train MBP network ----
            fake = mbp_net(x)
            recon_loss = ((fake - bary_proj) ** 2).sum(1).mean()
            d_fake = D(fake)
            mbp_loss = λ * recon_loss - d_fake.mean()

            opt_mbp.zero_grad()
            mbp_loss.backward()
            opt_mbp.step()

        if epoch % 100 == 0 or epoch == n_epochs - 1:
            print(f"[Epoch {epoch}] MBP Loss: {mbp_loss.item():.4f} | D Loss: {d_loss.item():.4f}")

    return mbp_net


# In[37]:


def compute_transport_plan(phi_net, psi_net, X_src, X_tgt, p, q, G, M, epsilon=0.01):
    phi_vals = phi_net(torch.tensor(X_src, dtype=torch.float32).to(device)).detach().cpu().numpy()  # (m,)
    psi_vals = psi_net(torch.tensor(X_tgt, dtype=torch.float32).to(device)).detach().cpu().numpy()  # (n,)

    m, n = len(X_src), len(X_tgt)
    pi = np.zeros((m, n))

    for i in range(m):
        for j in range(n):
            term = phi_vals[i] + psi_vals[j] - G[i, j]
            pi[i, j] = (1 / (2 * epsilon)) * M[i, j] * max(term, 0) * p[i] * q[j]

    return pi


# In[38]:


# Gọi lại tên cho rõ ràng nếu cần
X_src = x_src
X_tgt = x_tgt

# Giả sử G và M đã được tạo từ trước (như khi dùng KPG-RL primal)
# Nếu chưa, bạn cần tính lại G (guiding matrix) và M (mask matrix)
transport_plan = compute_transport_plan(
    phi, psi,
    X_src, X_tgt,
    p, q,
    G, M,
    epsilon=0.01
)


# In[39]:


mbp_net = MBPNet(input_dim=2).to(device)
D = Discriminator(input_dim=2).to(device)

mbp_net = train_mbp(
    mbp_net,
    D,
    X_src,
    X_tgt,
    transport_plan,
    p,
    q,
    n_epochs=1000,
    λ=10.0,
    β=10.0,
    batch_size=64
)

# Dự đoán điểm mới từ source
x_test = X_src  # hoặc: source_data nếu bạn dùng biến đó
x_mapped = mbp_net(x_test).detach().cpu().numpy()



# In[40]:


# Giả định bạn đã có các biến sau: X_src, X_tgt, transport_plan, mbp_net, Discriminator
# Và đang ở đúng device (cuda hoặc cpu)

# 1. Chuyển transport_plan về Tensor nếu nó là ndarray
if isinstance(transport_plan, np.ndarray):
    transport_plan_tensor = torch.tensor(transport_plan, dtype=torch.float32).to(X_tgt.device)
else:
    transport_plan_tensor = transport_plan.to(X_tgt.device)

# 2. Khởi tạo mạng MBP và Discriminator
mbp_net = MBPNet(input_dim=2).to(device)
D = Discriminator(input_dim=2).to(device)

# 3. Huấn luyện mạng MBP
mbp_net = train_mbp(
    mbp_net,
    D,
    X_src,
    X_tgt,
    transport_plan_tensor,
    p,
    q,
    n_epochs=1000,
    λ=10.0,
    β=10.0,
    batch_size=64
)

# 4. Dự đoán điểm mới từ source
x_test = X_src
x_mapped = mbp_net(x_test).detach().cpu().numpy()

# 5. Hàm trực quan hóa (đảm bảo bạn đã định nghĩa trước đó)
def visualize_transport_results(source_data, target_data, transport_plan, mbp_net):
    source_data = source_data.cpu()
    target_data = target_data.cpu()
    mbp_net = mbp_net.cpu()

    with torch.no_grad():
        # BP: Weighted average of target points
        bp_proj = (transport_plan @ target_data).cpu().numpy()
        # MBP
        mbp_proj = mbp_net(source_data).cpu().numpy()

    source_np = source_data.numpy()
    target_np = target_data.numpy()

    plt.figure(figsize=(15, 5))

    # Target
    plt.subplot(1, 3, 1)
    plt.scatter(target_np[:, 0], target_np[:, 1], c='green', label='Target', alpha=0.6)
    plt.title("Target Data")
    plt.legend()
    plt.axis("equal")

    # Barycentric Projection (BP)
    plt.subplot(1, 3, 2)
    plt.scatter(bp_proj[:, 0], bp_proj[:, 1], c='blue', label='BP(x)', alpha=0.6)
    plt.scatter(target_np[:, 0], target_np[:, 1], c='green', alpha=0.3)
    plt.title("Barycentric Projection (Blurry)")
    plt.legend()
    plt.axis("equal")

    # Manifold Barycentric Projection (MBP)
    plt.subplot(1, 3, 3)
    plt.scatter(mbp_proj[:, 0], mbp_proj[:, 1], c='red', label='MBP(x)', alpha=0.6)
    plt.scatter(target_np[:, 0], target_np[:, 1], c='green', alpha=0.3)
    plt.title("Manifold Barycentric Projection (Sharp)")
    plt.legend()
    plt.axis("equal")

    plt.suptitle("Comparison of BP vs MBP", fontsize=16)
    plt.tight_layout()
    plt.show()

# 6. Trực quan hóa kết quả
visualize_transport_results(X_src, X_tgt, transport_plan_tensor, mbp_net)


# In[41]:


def solve_partial_kpg_rl(p, q, C, G, M, keypoints_source, keypoints_target, s=0.8, A=10.0, xi=1.0):
    """
    Giải bài toán KPG-RL trong setting Partial OT (với dummy points) bằng LP.

    Args:
        p, q: phân phối gốc (không chuẩn hóa), mảng numpy 1D.
        C: ma trận chi phí gốc (m×n).
        G: guiding matrix gốc (m×n).
        M: mask matrix gốc (m×n).
        keypoints_source: chỉ số keypoints bên source.
        keypoints_target: chỉ số keypoints bên target.
        s: phần khối lượng cần match (ví dụ 0.8).
        A, xi: các hằng số mở rộng guiding matrix.

    Returns:
        pi_optimal: kế hoạch vận chuyển tối ưu (m×n).
    """
    m, n = C.shape
    p = np.asarray(p)
    q = np.asarray(q)

    # Dummy masses
    dummy_p_mass = np.sum(q) - s
    dummy_q_mass = np.sum(p) - s

    # 1. Extend p, q
    p_bar = np.append(p, dummy_p_mass)
    q_bar = np.append(q, dummy_q_mass)

    # 2. Extend guiding matrix G -> G_bar
    G_bar = np.zeros((m + 1, n + 1))
    G_bar[:m, :n] = G
    G_bar[:m, n] = xi  # source → dummy target
    G_bar[m, :n] = xi  # dummy source → target
    G_bar[m, n] = 2 * xi + A  # dummy → dummy

    # 3. Extend mask matrix M -> M_bar
    a = np.ones(m)
    a[keypoints_source] = 0
    b = np.ones(n)
    b[keypoints_target] = 0
    M_bar = np.ones((m + 1, n + 1))
    M_bar[:m, :n] = M
    M_bar[:m, n] = a
    M_bar[m, :n] = b
    M_bar[m, n] = 1

    import cvxpy as cp


    pi = cp.Variable((m + 1, n + 1), nonneg=True)

    # Apply mask
    G_masked = cp.multiply(M_bar, G_bar)
    obj = cp.sum(cp.multiply(G_masked, pi))
    constraints = [
        cp.sum(pi, axis=1) == p_bar,  # row sums = p_bar
        cp.sum(pi, axis=0) == q_bar   # col sums = q_bar
    ]
    prob = cp.Problem(cp.Minimize(obj), constraints)
    solvers = cp.installed_solvers()
    if 'GUROBI' in solvers:
       solver = cp.GUROBI
    elif 'ECOS' in solvers:
       solver = cp.ECOS
    elif 'SCS' in solvers:
       solver = cp.SCS
    else:
       raise RuntimeError("No suitable solver installed")

    prob.solve(solver=solver)
    # 5. Extract real part of the transport plan (top-left block)
    pi_optimal = pi.value[:m, :n]
    return pi_optimal


# In[42]:



# In[1]:


import cvxpy as cp
print(cp.installed_solvers())


# In[ ]:


get_ipython().system('pip install ecos')


# In[ ]:


# Tính lại C nếu chưa có
if not isinstance(C, np.ndarray) or len(C.shape) != 2:
    C = cdist(X_src.cpu().numpy(), X_tgt.cpu().numpy(), metric='sqeuclidean')

keypoints_source = np.array(keypoints_source, dtype=int)
keypoints_target = np.array(keypoints_target, dtype=int)


# Gọi hàm partial KPG-RL
pi_partial = solve_partial_kpg_rl(p, q, C, G, M, keypoints_source, keypoints_target, s=0.8)


# In[ ]:


import matplotlib.pyplot as plt
import numpy as np
import torch

def visualize_partial_ot(X_src, X_tgt, pi_full, pi_partial, s=0.8, threshold=1e-3):
    X_src = X_src.cpu().numpy() if isinstance(X_src, torch.Tensor) else X_src
    X_tgt = X_tgt.cpu().numpy() if isinstance(X_tgt, torch.Tensor) else X_tgt

    m, d = X_src.shape
    n, _ = X_tgt.shape

    # Dummy point positions (chỉ để hiển thị, không dùng khi huấn luyện)
    dummy_src = np.mean(X_src, axis=0) + np.array([0, -1.5])
    dummy_tgt = np.mean(X_tgt, axis=0) + np.array([0, +1.5])

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))

    # === FULL OT ===
    axs[0].scatter(X_src[:, 0], X_src[:, 1], color='blue', label='Source')
    axs[0].scatter(X_tgt[:, 0], X_tgt[:, 1], color='green', label='Target')

    # Draw lines from source to target weighted by pi_full
    for i in range(m):
        for j in range(n):
            if pi_full[i, j] > threshold:
                axs[0].plot(
                    [X_src[i, 0], X_tgt[j, 0]],
                    [X_src[i, 1], X_tgt[j, 1]],
                    color='gray',
                    alpha=min(1.0, pi_full[i, j] * 50)
                )
    axs[0].set_title("Full OT Transport Plan")
    axs[0].legend()
    axs[0].axis("equal")

    # === PARTIAL OT ===
    axs[1].scatter(X_src[:, 0], X_src[:, 1], color='blue', label='Source')
    axs[1].scatter(X_tgt[:, 0], X_tgt[:, 1], color='green', label='Target')
    axs[1].scatter(*dummy_src, color='red', label='Dummy Source', marker='x', s=100)
    axs[1].scatter(*dummy_tgt, color='orange', label='Dummy Target', marker='x', s=100)

    for i in range(m):
        for j in range(n):
            if pi_partial[i, j] > threshold:
                axs[1].plot(
                    [X_src[i, 0], X_tgt[j, 0]],
                    [X_src[i, 1], X_tgt[j, 1]],
                    color='black',
                    alpha=min(1.0, pi_partial[i, j] * 50)
                )

    # Optional: show dummy connections if you extended transport plan to include them
    # Example: if you computed pi_partial_full (shape (m+1, n+1)), you could show:
    # - lines from dummy_src to X_tgt[j]
    # - lines from X_src[i] to dummy_tgt

    axs[1].set_title(f"Partial OT Transport Plan (s = {s})")
    axs[1].legend()
    axs[1].axis("equal")

    plt.suptitle("Comparison: Full vs Partial Optimal Transport", fontsize=16)
    plt.tight_layout()
    plt.show()


# In[ ]:


visualize_partial_ot(X_src, X_tgt, pi_opt, pi_partial, s=0.8)


# In[8]:


# Cài đặt nếu chưa có
get_ipython().system('pip install torchvision')

# Import thư viện
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from torchvision.io import read_image
import pandas as pd
import os
from PIL import Image


# In[11]:


transform_mnist = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

mnist_train = datasets.MNIST(root='data/mnist', train=True, download=True, transform=transform_mnist)
mnist_test = datasets.MNIST(root='data/mnist', train=False, download=True, transform=transform_mnist)

mnist_loader = DataLoader(mnist_train, batch_size=64, shuffle=True)


# In[12]:


# Tải Chinese MNIST từ Kaggle: https://www.kaggle.com/datasets/gpreda/chinese-mnist
# Giải nén vào thư mục 'chinese_mnist' theo cấu trúc ở đầu notebook
print("⚠ Chạy cell giải nén ở đầu notebook nếu chưa có dữ liệu")


# In[14]:


# Giải nén Chinese MNIST (chạy nếu đã tải archive.zip)
import zipfile
import os

if os.path.exists("archive.zip"):
    with zipfile.ZipFile("archive.zip", 'r') as zip_ref:
        zip_ref.extractall("chinese_mnist")
    print("✓ Giải nén thành công!")
else:
    print("❌ Không tìm thấy archive.zip. Vui lòng tải từ Kaggle.")


# In[15]:


import pandas as pd

csv_path = "chinese_mnist/chinese_mnist.csv"  # đường dẫn đến file CSV
df = pd.read_csv(csv_path)

print(df.columns)  # xem các cột có đúng không
print(df.head())   # xem vài dòng đầu tiên


# In[16]:


import os
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image

class ChineseMNISTDataset(Dataset):
    def __init__(self, img_dir, csv_file, transform=None):
        self.img_dir = img_dir
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        suite_id = row['suite_id']
        sample_id = row['sample_id']
        code = row['code']

        filename = f"input_{suite_id}_{sample_id}_{code}.jpg"
        img_path = os.path.join(self.img_dir, filename)

        image = Image.open(img_path).convert("L")

        if self.transform:
            image = self.transform(image)

        label = code - 1  # Chinese MNIST dùng 1–15, chuyển về 0–14
        return image, label


# In[19]:


from torchvision import transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = ChineseMNISTDataset(
    img_dir='chinese_mnist/data/data',
    csv_file='chinese_mnist/chinese_mnist.csv',
    transform=transform
)

img, label = dataset[0]
print("Số mẫu:", len(dataset))
print("Kích thước ảnh:", img.shape)
print("Nhãn:", label)


# In[20]:


img, label = dataset[0]
print("Số mẫu:", len(dataset))
print("Kích thước ảnh:", img.shape)
print("Nhãn:", label)

plt.imshow(img.squeeze(), cmap='gray')
plt.title(f"Label: {label}")
plt.axis('off')
plt.show()


# In[22]:


# Kiểm tra cấu trúc thư mục Chinese MNIST
os.listdir("chinese_mnist/data/data")[:10]  # Hiển thị 10 file đầu tiên


# In[23]:


import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, datasets
import numpy as np
import matplotlib.pyplot as plt


# In[24]:


class TransportMap(nn.Module):
    def __init__(self, input_dim=784):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, input_dim)
        )

    def forward(self, x):
        return self.net(x)


# In[25]:


# 10 keypoints (0→0, 1→1, ..., 9→9) dùng làm cặp hướng dẫn
def get_keypoints_from_data(source_data, target_data, num_classes=10):
    keypoints_src = []
    keypoints_tgt = []
    for i in range(num_classes):
        src_img = next((x for x, y in source_data if y == i), None)
        tgt_img = next((x for x, y in target_data if y == i), None)
        if src_img is not None and tgt_img is not None:
            keypoints_src.append(src_img.view(-1))
            keypoints_tgt.append(tgt_img.view(-1))
    return torch.stack(keypoints_src), torch.stack(keypoints_tgt)


# In[26]:


def barycentric_projection(x, transport_map, manifold_data):
    mapped = transport_map(x)
    distances = ((manifold_data - mapped.unsqueeze(1))**2).sum(dim=2)  # [B, N]
    weights = torch.softmax(-distances, dim=1)
    projected = torch.bmm(weights.unsqueeze(1), manifold_data).squeeze(1)
    return projected


# In[27]:


def train_kpg_mbp(source_loader, target_data_tensor, key_src, key_tgt, epochs=10):
    model = TransportMap().to('cuda' if torch.cuda.is_available() else 'cpu')
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        for imgs, _ in source_loader:
            imgs = imgs.view(imgs.size(0), -1).to(model.net[0].weight.device)

            # Barycentric projection
            mapped = model(imgs)
            projected = barycentric_projection(imgs, model, target_data_tensor)

            loss = loss_fn(mapped, projected)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

    return model


# In[28]:


def visualize_translation(model, dataloader):
    model.eval()
    imgs, _ = next(iter(dataloader))
    imgs = imgs.view(imgs.size(0), -1)
    mapped = model(imgs.to(model.net[0].weight.device)).cpu().view(-1, 1, 28, 28)

    fig, axs = plt.subplots(2, 10, figsize=(15, 3))
    for i in range(10):
        axs[0, i].imshow(imgs[i].view(28, 28), cmap='gray')
        axs[1, i].imshow(mapped[i].view(28, 28), cmap='gray')
        axs[0, i].axis('off')
        axs[1, i].axis('off')
    plt.show()


# In[29]:


import torch
import numpy as np
from scipy.optimize import linprog
import torch.nn.functional as F

def solve_ot_plan(source, target, keypoints=None, eps=1e-5):
    """
    Args:
        source: Tensor [B1, D]
        target: Tensor [B2, D]
        keypoints: ignored here (kept for API)
    Returns:
        gamma: Tensor [B1, B2] - transport plan
    """
    B1, B2 = source.size(0), target.size(0)

    source_np = source.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()

    # Cost matrix [B1 x B2]
    C = np.linalg.norm(source_np[:, None, :] - target_np[None, :, :], axis=2)
    c = C.flatten()

    a = np.ones(B1) / B1
    b = np.ones(B2) / B2

    A_eq = []
    b_eq = []

    for i in range(B1):
        row = np.zeros(B1 * B2)
        row[i * B2:(i + 1) * B2] = 1
        A_eq.append(row)
        b_eq.append(a[i])

    for j in range(B2):
        col = np.zeros(B1 * B2)
        col[j::B2] = 1
        A_eq.append(col)
        b_eq.append(b[j])

    A_eq = np.stack(A_eq)
    b_eq = np.array(b_eq)
    bounds = [(0, 1) for _ in range(B1 * B2)]

    result = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')

    if result.success:
        gamma = result.x.reshape(B1, B2)
        gamma = torch.tensor(gamma, dtype=torch.float32, device=source.device)
    else:
        print("OT solver failed:", result.message)
        gamma = torch.zeros(B1, B2, device=source.device)

    return gamma


# In[30]:


class Encoder(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim)
        )

    def forward(self, x):
        return self.encoder(x)

class Decoder(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 28 * 28),
            nn.Tanh(),
            nn.Unflatten(1, (1, 28, 28))
        )

    def forward(self, z):
        return self.decoder(z)


# In[31]:


def compute_ot_loss(source_feats, target_feats, keypoints):
    # source_feats, target_feats: [B, D]
    # keypoints: List[int] of known pairs (source_label, target_label)
    transport_plan = solve_ot_plan(source_feats, target_feats, keypoints)
    loss = torch.sum(transport_plan * torch.cdist(source_feats, target_feats))
    return loss


# In[32]:


from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Transform cho cả hai tập
transform_mnist = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Source: MNIST
mnist_train = datasets.MNIST(root='data/mnist', train=True, download=True, transform=transform_mnist)
mnist_loader = DataLoader(mnist_train, batch_size=64, shuffle=True, drop_last=True)

# Target: Chinese MNIST
transform_chinese = transforms.Compose([
    transforms.Resize((28, 28)),  # Resize về 28x28 để đồng nhất với MNIST
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

chinese_dataset = ChineseMNISTDataset(
    img_dir='chinese_mnist/data/data',
    csv_file='chinese_mnist/chinese_mnist.csv',
    transform=transform_chinese
)
chinese_loader = DataLoader(chinese_dataset, batch_size=64, shuffle=True, drop_last=True)

# Gán vào biến huấn luyện
source_loader = mnist_loader
target_loader = chinese_loader


# In[ ]:


import torch
import torch.nn as nn
import torch.optim as optim

# Chọn thiết bị phù hợp (GPU nếu có, nếu không thì dùng CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Khởi tạo encoder, decoder và chuyển sang device
encoder = Encoder().to(device)
decoder = Decoder().to(device)

optimizer = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3)
reconstruction_loss_fn = nn.MSELoss()

for epoch in range(20):
    for (src_imgs, src_labels), (tgt_imgs, tgt_labels) in zip(source_loader, target_loader):
        if src_imgs.size(0) != tgt_imgs.size(0):
          continue  # bỏ qua batch không đều


        src_imgs = src_imgs.to(device)
        tgt_imgs = tgt_imgs.to(device)

        # Encode
        src_feats = encoder(src_imgs)
        tgt_feats = encoder(tgt_imgs)

        # Tính OT loss được hướng dẫn bởi keypoints
        keypoints = [(i, i) for i in range(10)]  # ví dụ với MNIST
        ot_loss = compute_ot_loss(src_feats, tgt_feats, keypoints)

        # MBP: barycentric projection từ src -> tgt theo OT plan
        # (giản lược để demo, bạn có thể dùng bản đúng từ paper)
        projected_feats = src_feats - torch.autograd.grad(ot_loss, src_feats, retain_graph=True, create_graph=True)[0]

        # Reconstruct từ projected features
        reconstructed_imgs = decoder(projected_feats)
        recon_loss = reconstruction_loss_fn(reconstructed_imgs, tgt_imgs)

        loss = recon_loss + ot_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch}: Recon Loss = {recon_loss.item():.4f}, OT Loss = {ot_loss.item():.4f}")


# In[ ]:


import matplotlib.pyplot as plt

encoder.eval()
decoder.eval()

with torch.no_grad():
    for (src_imgs, _), (tgt_imgs, _) in zip(source_loader, target_loader):
        src_imgs = src_imgs.to(device)
        tgt_imgs = tgt_imgs.to(device)

        src_feats = encoder(src_imgs)  # [B, D]
        tgt_feats = encoder(tgt_imgs)  # [B, D]

        keypoints = [(i, i) for i in range(10)]
        gamma = solve_ot_plan(src_feats, tgt_feats, keypoints)  # [B, B]
        projected_feats = gamma @ tgt_feats  # [B, D]

        reconstructed_imgs = decoder(projected_feats)

        # Hiển thị kết quả
        fig, axs = plt.subplots(1, 3, figsize=(9, 3))
        axs[0].imshow(src_imgs[0].cpu().squeeze(), cmap='gray')
        axs[0].set_title("Source")
        axs[1].imshow(reconstructed_imgs[0].cpu().squeeze(), cmap='gray')
        axs[1].set_title("Projected Recon")
        axs[2].imshow(tgt_imgs[0].cpu().squeeze(), cmap='gray')
        axs[2].set_title("Target")
        for ax in axs:
            ax.axis("off")
        plt.show()

        break


# In[ ]:


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# TransportNet: T(x)
class TransportNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def forward(self, x):
        return self.net(x)

# Discriminator: D(x)
class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x)


# In[ ]:


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

encoder = Encoder().to(device)
decoder = Decoder().to(device)
T = TransportNet(input_dim=128).to(device)  # giả sử encoder.output_dim có sẵn
D = Discriminator(128).to(device)

optimizer_T = optim.Adam(T.parameters(), lr=1e-4)
optimizer_D = optim.Adam(D.parameters(), lr=1e-4)
optimizer_ED = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-4)

reconstruction_loss_fn = nn.MSELoss()
lambda_mbp = 10
beta_gp = 10


# In[ ]:


for epoch in range(1, 21):
    for (src_imgs, _), (tgt_imgs, _) in zip(source_loader, target_loader):
        src_imgs = src_imgs.to(device)
        tgt_imgs = tgt_imgs.to(device)

        # ==== Encode ====
        src_feats = encoder(src_imgs)
        tgt_feats = encoder(tgt_imgs)

        # ==== OT plan ====
        with torch.no_grad():  # Không cần gradient
            keypoints = [(i, i) for i in range(10)]
            gamma = solve_ot_plan(src_feats, tgt_feats, keypoints)  # [B, B]
            tbp = torch.matmul(gamma, tgt_feats)  # TBP: barycentric projection

        # ==== Train T(x): TransportNet ====
        projected = T(src_feats)
        loss_bp = F.mse_loss(projected, tbp)
        loss_adv_T = -D(projected).mean()
        loss_T = lambda_mbp * loss_bp + loss_adv_T

        optimizer_T.zero_grad()
        loss_T.backward()
        optimizer_T.step()

        # ==== Train D: Discriminator ====
        real = tgt_feats.detach()
        fake = projected.detach()

        B = min(real.size(0), fake.size(0))  # lấy batch nhỏ hơn

        real = real[:B]
        fake = fake[:B]

        alpha = torch.rand(B, 1).to(device)
        interpolates = (alpha * real + (1 - alpha) * fake).requires_grad_(True)

        d_interpolates = D(interpolates)

        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(d_interpolates),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        gp = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        loss_D = -D(real).mean() + D(fake).mean() + beta_gp * gp

        optimizer_D.zero_grad()
        loss_D.backward()
        optimizer_D.step()

        # ==== Train Decoder ====
        recon_imgs = decoder(projected.detach())  # tách đồ thị để không lưu backward vào projected
        recon_loss = reconstruction_loss_fn(recon_imgs, tgt_imgs)

        optimizer_ED.zero_grad()
        recon_loss.backward()
        optimizer_ED.step()

    print(f"Epoch {epoch}: Recon={recon_loss.item():.4f} | BP={loss_bp.item():.4f} | AdvT={loss_adv_T.item():.4f} | D={loss_D.item():.4f}")


# In[ ]:


encoder.eval()
T.eval()
decoder.eval()

with torch.no_grad():
    for (src_imgs, _), (tgt_imgs, _) in zip(source_loader, target_loader):
        src_imgs = src_imgs.to(device)
        tgt_imgs = tgt_imgs.to(device)

        src_feats = encoder(src_imgs)
        projected = T(src_feats)
        recon_imgs = decoder(projected)

        # Hiển thị kết quả
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, 3, figsize=(9, 3))
        axs[0].imshow(src_imgs[0].cpu().squeeze(), cmap='gray')
        axs[0].set_title("Source")
        axs[1].imshow(recon_imgs[0].cpu().squeeze(), cmap='gray')
        axs[1].set_title("MBP Recon")
        axs[2].imshow(tgt_imgs[0].cpu().squeeze(), cmap='gray')
        axs[2].set_title("Target")
        for ax in axs: ax.axis("off")
        plt.show()
        break


# In[ ]:



# In[ ]:


import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from sklearn.metrics import accuracy_score
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import mean_squared_error as compare_mse
from pytorch_fid import fid_score
import os
from PIL import Image
from tqdm import tqdm

encoder.eval()
T.eval()
decoder.eval()

reconstructed_images = []
target_images = []
correct = 0
total = 0
mse_total = 0
psnr_total = 0

# Optional: classifier for accuracy
# classifier = PretrainedClassifier().to(device).eval()

for (src_imgs, _), (tgt_imgs, tgt_labels) in tqdm(zip(source_loader, target_loader), total=len(source_loader)):
    src_imgs = src_imgs.to(device)
    tgt_imgs = tgt_imgs.to(device)

    with torch.no_grad():
        src_feats = encoder(src_imgs)
        projected = T(src_feats)
        recon_imgs = decoder(projected)

    # Save reconstructed and target images for FID
    for r, t in zip(recon_imgs, tgt_imgs):
        reconstructed_images.append(r.cpu())
        target_images.append(t.cpu())

    # --- PSNR + MSE ---
    for r_img, t_img in zip(recon_imgs, tgt_imgs):
        r_np = r_img.squeeze().cpu().numpy()
        t_np = t_img.squeeze().cpu().numpy()
        mse_total += compare_mse(r_np, t_np)
        psnr_total += compare_psnr(t_np, r_np, data_range=1.0)

    # --- Accuracy (if classifier available) ---
    # pred_labels = classifier(recon_imgs).argmax(dim=1)
    # correct += (pred_labels == tgt_labels.to(device)).sum().item()
    # total += tgt_labels.size(0)

# ==== Trung bình các chỉ số ====
n = len(reconstructed_images)
avg_mse = mse_total / n
avg_psnr = psnr_total / n
# acc = correct / total * 100 if total > 0 else None

print(f"[EVAL] MSE: {avg_mse:.4f} | PSNR: {avg_psnr:.2f}dB")
# if acc: print(f"[EVAL] Accuracy: {acc:.2f}%")

# ==== Lưu ảnh để tính FID ====
def save_images(img_list, folder):
    os.makedirs(folder, exist_ok=True)
    for i, img in enumerate(img_list):
        img_pil = transforms.ToPILImage()(img)
        img_pil.save(f"{folder}/{i:04d}.png")

save_images(reconstructed_images, "eval/recon")
save_images(target_images, "eval/target")

# ==== Tính FID ====
fid = fid_score.calculate_fid_given_paths(["eval/recon", "eval/target"], batch_size=32, device=device, dims=2048)
print(f"[EVAL] FID: {fid:.2f}")

# ==== Hiển thị nhiều ảnh ====
grid = make_grid(torch.stack(reconstructed_images[:8]), nrow=4, normalize=True)
plt.figure(figsize=(8, 2))
plt.imshow(np.transpose(grid.numpy(), (1, 2, 0)))
plt.title("Reconstructed Images")
plt.axis("off")
plt.show()

grid_tgt = make_grid(torch.stack(target_images[:8]), nrow=4, normalize=True)
plt.figure(figsize=(8, 2))
plt.imshow(np.transpose(grid_tgt.numpy(), (1, 2, 0)))
plt.title("Target Images")
plt.axis("off")
plt.show()


# 

# ### Factorized Gromov0Wasserstein (Low0Rank OT)
# xây dựng một biến thể GW xấp xỉ hạng thấp để so sánh trực tiếp với phiên bản GW điều chuẩn.

# In[ ]:


# ==================== FACTORIZED GROMOV-WASSERSTEIN (Low-Rank OT) ====================
# Block này định nghĩa toàn bộ helper + thuật toán factorized GW để so sánh với regularized GW
# Flow: (1) Hàm tiện ích → (2) Factorized GW optimizer → (3) Regularized GW baseline → (4) Đo memory/metrics → (5) Dataset loaders → (6) Hàm vẽ

import os
import math
import time
import tracemalloc
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA
from torchvision import datasets, transforms
import torch
import torch.nn.functional as F
import ot

# Thiết lập device và RNG
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RNG = np.random.default_rng(42)

# ---------------------------- BƯỚC 1: HÀM TIỆN ÍCH ---------------------------- #
# Các hàm hỗ trợ: tính cost matrix, GW loss, Sinkhorn projection
def build_cost_matrix(X: np.ndarray) -> np.ndarray:
    """Tạo ma trận chi phí bình phương giữa mọi cặp điểm."""
    diffs = X[:, None, :] - X[None, :, :]
    return np.sum(diffs**2, axis=-1).astype(np.float32)

def gw_loss_numpy(C1, C2, T, p, q):
    """Tính GW loss dùng công thức rút gọn (không tạo tensor 4D)."""
    outer_p = np.outer(p, p)
    outer_q = np.outer(q, q)
    term1 = np.sum((C1**2) * outer_p)
    term2 = np.sum((C2**2) * outer_q)
    term3 = np.sum((C1 @ T) * (T @ C2))
    return float(term1 + term2 - 2.0 * term3)

def sinkhorn_projection(K: torch.Tensor, p: torch.Tensor, q: torch.Tensor, n_iter: int = 80, eps: float = 1e-9) -> torch.Tensor:
    """Chuẩn hóa ma trận dương K về đúng biên p, q bằng Sinkhorn."""
    u = torch.ones_like(p, device=K.device)
    v = torch.ones_like(q, device=K.device)
    K_clamped = torch.clamp(K, min=eps)
    for _ in range(n_iter):
        Kv = K_clamped @ v
        Kv = torch.clamp(Kv, min=eps)
        u = p / Kv
        KTu = K_clamped.t() @ u
        KTu = torch.clamp(KTu, min=eps)
        v = q / KTu
    return (u[:, None] * K_clamped) * v[None, :]

def gw_loss_torch(C1_t, C2_t, T_t, p_t, q_t):
    """GW loss phiên bản torch để tối ưu gradient."""
    outer_p = torch.outer(p_t, p_t)
    outer_q = torch.outer(q_t, q_t)
    term1 = torch.sum((C1_t**2) * outer_p)
    term2 = torch.sum((C2_t**2) * outer_q)
    term3 = torch.sum((C1_t @ T_t) * (T_t @ C2_t))
    return term1 + term2 - 2.0 * term3

# ---------------------------- BƯỚC 2: FACTORIZED GW OPTIMIZER ---------------------------- #
# Xấp xỉ ma trận vận chuyển T bằng phân rã hạng thấp: T ≈ U @ V^T
# Tối ưu U, V bằng Adam + Sinkhorn projection để giữ ràng buộc biên
def factorized_gw(C1, C2, p, q, rank: int = 32, iters: int = 400, lr: float = 5e-2, sinkhorn_iter: int = 80, verbose: bool = False):
    """Tối ưu GW với kế hoạch vận chuyển hạng thấp T ≈ U V^T."""
    # Chuyển sang torch tensor
    n, m = C1.shape[0], C2.shape[0]
    C1_t = torch.tensor(C1, dtype=torch.float32, device=DEVICE)
    C2_t = torch.tensor(C2, dtype=torch.float32, device=DEVICE)
    p_t = torch.tensor(p, dtype=torch.float32, device=DEVICE)
    q_t = torch.tensor(q, dtype=torch.float32, device=DEVICE)

    # Khởi tạo U (n x rank), V (m x rank) ngẫu nhiên
    U = torch.nn.Parameter(0.1 * torch.randn(n, rank, device=DEVICE))
    V = torch.nn.Parameter(0.1 * torch.randn(m, rank, device=DEVICE))
    optimizer = torch.optim.Adam([U, V], lr=lr)

    # Tracking loss và plan tốt nhất
    history = []
    best_loss = float("inf")
    best_plan = None

    tic = time.perf_counter()
    # Vòng lặp tối ưu: mỗi vòng tính T = U @ V^T, chiếu bằng Sinkhorn, rồi backward GW loss
    for it in range(1, iters + 1):
        optimizer.zero_grad()
        # Đảm bảo U, V dương bằng softplus
        U_pos = F.softplus(U)
        V_pos = F.softplus(V)
        # Tạo raw plan từ phân rã hạng thấp
        raw_plan = torch.matmul(U_pos, V_pos.t()) + 1e-6
        # Chiếu về đúng biên p, q bằng Sinkhorn
        T_t = sinkhorn_projection(raw_plan, p_t, q_t, n_iter=sinkhorn_iter)
        # Tính GW loss
        loss = gw_loss_torch(C1_t, C2_t, T_t, p_t, q_t)
        # Backward và cập nhật U, V
        loss.backward()
        torch.nn.utils.clip_grad_norm_([U, V], max_norm=5.0)
        optimizer.step()

        # Lưu loss và plan tốt nhất
        loss_val = float(loss.detach().cpu())
        history.append(loss_val)
        if loss_val < best_loss:
            best_loss = loss_val
            best_plan = T_t.detach().cpu().numpy()
        if verbose and (it % 50 == 0):
            print(f"[Factorized GW] iter={it:04d} loss={loss_val:.5f}")

    runtime = time.perf_counter() - tic
    return {
        "plan": best_plan,
        "loss": best_loss,
        "history": history,
        "runtime": runtime,
    }

# ---------------------------- BƯỚC 3: REGULARIZED GW BASELINE ---------------------------- #
# Gọi POT entropic GW để so sánh
def regularized_gw(C1, C2, p, q, epsilon: float = 5e-3):
    """GW điều chuẩn entropic từ POT để làm baseline."""
    tic = time.perf_counter()
    plan = ot.gromov.entropic_gromov_wasserstein(C1, C2, p, q, loss_fun="square_loss", epsilon=epsilon, verbose=False)
    runtime = time.perf_counter() - tic
    return {
        "plan": plan,
        "runtime": runtime,
    }

# ---------------------------- BƯỚC 4: ĐO MEMORY VÀ METRICS ---------------------------- #
# Wrapper đo peak memory khi chạy hàm
def run_with_memory(func, *args, **kwargs):
    """Đo thêm peak memory (MB) trong lúc chạy hàm."""
    tracemalloc.start()
    output = func(*args, **kwargs)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return output, peak / (1024**2)

def barycentric_projection(T: np.ndarray, X_tgt: np.ndarray) -> np.ndarray:
    """Ảnh barycentric của nguồn trong không gian đích."""
    weights = T / (T.sum(axis=1, keepdims=True) + 1e-12)
    return weights @ X_tgt

def mse_and_psnr(mapped: np.ndarray, reference: np.ndarray, data_range: float = 1.0):
    """Tính MSE và PSNR giữa hai bộ mẫu."""
    mse = float(np.mean((mapped - reference)**2))
    if mse == 0:
        psnr = float("inf")
    else:
        psnr = 10.0 * math.log10((data_range**2) / mse)
    return mse, psnr

# ---------------------------- BƯỚC 5: DATASET LOADERS ---------------------------- #
# Hàm tạo Two Moons nguồn/đích (đích bị xoay)
def dataset_two_moons(n_samples: int = 300, noise: float = 0.05, angle_deg: float = 45.0):
    """Sinh dữ liệu Two Moons và xoay miền đích."""
    Xs, ys = make_moons(n_samples=n_samples, noise=noise, random_state=42)
    theta = np.deg2rad(angle_deg)
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    Xt = Xs @ rot.T
    Xt += np.array([0.5, 0.1])
    return Xs.astype(np.float32), Xt.astype(np.float32)

def dataset_mnist_vs_chinese(n_per_class: int = 40, image_size: int = 28, seed: int = 42):
    """
    Lấy paired matching MNIST (1-8) ↔ Chinese MNIST (一二三四五六七八).
    Mỗi chữ số nguồn tương ứng đúng với chữ Hán đích cùng nghĩa.
    """
    transform = transforms.Compose([transforms.ToTensor()])
    mnist = datasets.MNIST(root="mnist_data", train=True, download=True, transform=transform)
    
    # Chỉ lấy chữ số 1-8 từ MNIST (bỏ 0 và 9)
    X_mnist = []
    for digit in range(1, 9):  # 1, 2, 3, 4, 5, 6, 7, 8
        idx = torch.where(mnist.targets == digit)[0][:n_per_class]
        imgs = mnist.data[idx].numpy().astype(np.float32) / 255.0
        X_mnist.append(imgs.reshape(len(imgs), -1))
    X_mnist = np.concatenate(X_mnist, axis=0)

    # Mapping chữ số MNIST → code Chinese MNIST
    # 1→2(一), 2→3(二), 3→4(三), 4→5(四), 5→6(五), 6→7(六), 7→8(七), 8→9(八)
    digit_to_code = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9}
    
    df = pd.read_csv("chinese_mnist/chinese_mnist.csv")
    X_chinese = []
    for digit in range(1, 9):  # 1-8
        code = digit_to_code[digit]
        subset = df[df["code"] == code]
        take = min(n_per_class, len(subset))
        chosen = subset.sample(n=take, random_state=seed + digit)
        digit_imgs = []
        for _, row in chosen.iterrows():
            filename = f"chinese_mnist/data/data/input_{row['suite_id']}_{row['sample_id']}_{row['code']}.jpg"
            with Image.open(filename) as img:
                arr = np.array(img.convert("L").resize((image_size, image_size)), dtype=np.float32) / 255.0
            digit_imgs.append(arr.reshape(-1))
        X_chinese.append(np.stack(digit_imgs, axis=0))
    X_chinese = np.concatenate(X_chinese, axis=0)
    
    match = min(len(X_mnist), len(X_chinese))
    return X_mnist[:match], X_chinese[:match]

# ---------------------------- BƯỚC 6: HÀM VẼ VÀ SUMMARY ---------------------------- #
# Chuyển list kết quả thành DataFrame
def summarize_metrics(results):
    """Chuyển dict kết quả thành DataFrame dễ đọc."""
    rows = []
    for item in results:
        base = {
            "dataset": item["dataset"],
            "method": item["method"],
            "gw_loss": item["gw_loss"],
            "mse": item["mse"],
            "psnr": item["psnr"],
            "runtime_s": item["runtime"],
        }
        if "memory" in item:
            base["peak_memory_mb"] = item["memory"]
        rows.append(base)
    return pd.DataFrame(rows)

def plot_two_moons(Xs, Xt, mapped_reg, mapped_fac):
    """Vẽ so sánh trực quan trên dữ liệu 2D."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].scatter(Xs[:, 0], Xs[:, 1], c="#1f77b4", s=10, label="Nguồn")
    axes[0].scatter(Xt[:, 0], Xt[:, 1], c="#ff7f0e", s=10, label="Đích", alpha=0.6)
    axes[0].set_title("Two Moons ban đầu")
    axes[0].legend()

    axes[1].scatter(mapped_reg[:, 0], mapped_reg[:, 1], c="#2ca02c", s=10, label="Nguồn→Đích")
    axes[1].scatter(Xt[:, 0], Xt[:, 1], c="#ff7f0e", s=10, alpha=0.3)
    axes[1].set_title("Regularized GW")

    axes[2].scatter(mapped_fac[:, 0], mapped_fac[:, 1], c="#d62728", s=10, label="Nguồn→Đích")
    axes[2].scatter(Xt[:, 0], Xt[:, 1], c="#ff7f0e", s=10, alpha=0.3)
    axes[2].set_title("Factorized GW")
    plt.show()

def plot_transport_heatmaps(T_reg, T_fac, title_suffix=""):
    """Hiển thị heatmap của hai kế hoạch vận chuyển."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.heatmap(T_reg, ax=axes[0], cmap="magma")
    axes[0].set_title(f"Regularized GW {title_suffix}")
    sns.heatmap(T_fac, ax=axes[1], cmap="magma")
    axes[1].set_title(f"Factorized GW {title_suffix}")
    plt.show()

def plot_pca_embeddings(mapped_reg, mapped_fac, Xt, title_prefix="MNIST→Chinese"):
    """PCA 2D cho embedding kết quả."""
    pca = PCA(n_components=2, random_state=42)
    stacked = np.vstack([mapped_reg, mapped_fac, Xt])
    coords = pca.fit_transform(stacked)
    n = len(mapped_reg)
    axes = plt.figure(figsize=(10, 4)).subplots(1, 2)
    axes[0].scatter(coords[:n, 0], coords[:n, 1], s=5, label="Regularized")
    axes[0].scatter(coords[-len(Xt):, 0], coords[-len(Xt):, 1], s=5, alpha=0.3, label="Đích")
    axes[0].set_title(f"{title_prefix} - Regularized")
    axes[0].legend()

    axes[1].scatter(coords[n:2*n, 0], coords[n:2*n, 1], s=5, label="Factorized")
    axes[1].scatter(coords[-len(Xt):, 0], coords[-len(Xt):, 1], s=5, alpha=0.3, label="Đích")
    axes[1].set_title(f"{title_prefix} - Factorized")
    axes[1].legend()
    plt.show()

def show_digit_grid(tensors, title, n_cols: int = 8, img_size: int = 28):
    """Vẽ một lưới ảnh để quan sát trực quan."""
    n_imgs = min(len(tensors), n_cols)
    fig, axes = plt.subplots(1, n_imgs, figsize=(2*n_imgs, 2))
    for ax, img in zip(np.atleast_1d(axes), tensors[:n_imgs]):
        ax.imshow(img.reshape(img_size, img_size), cmap="gray")
        plt.show()
        ax.axis("off")
        fig.suptitle(title)


# In[ ]:


# So sánh Regularized GW vs Factorized GW trên Two Moons và MNIST→Chinese
# Đo runtime, memory, GW loss, MSE, PSNR và vẽ kết quả
sns.set_theme(style="whitegrid")
all_results = []

# -------------------------- Dataset: Two Moons -------------------------- #
Xs_tm, Xt_tm = dataset_two_moons(n_samples=300, noise=0.05, angle_deg=45)
C1_tm = build_cost_matrix(Xs_tm)
C2_tm = build_cost_matrix(Xt_tm)
n_tm = len(Xs_tm)
p_tm = np.full(n_tm, 1.0 / n_tm, dtype=np.float32)
q_tm = np.full(len(Xt_tm), 1.0 / len(Xt_tm), dtype=np.float32)

reg_tm, mem_reg_tm = run_with_memory(regularized_gw, C1_tm, C2_tm, p_tm, q_tm, 5e-3)
loss_reg_tm = gw_loss_numpy(C1_tm, C2_tm, reg_tm["plan"], p_tm, q_tm)
mapped_reg_tm = barycentric_projection(reg_tm["plan"], Xt_tm)
mse_reg_tm, psnr_reg_tm = mse_and_psnr(mapped_reg_tm, Xt_tm)
all_results.append({
    "dataset": "Two Moons",
    "method": "Regularized",
    "gw_loss": loss_reg_tm,
    "mse": mse_reg_tm,
    "psnr": psnr_reg_tm,
    "runtime": reg_tm["runtime"],
    "memory": mem_reg_tm,
})

fac_tm, mem_fac_tm = run_with_memory(factorized_gw, C1_tm, C2_tm, p_tm, q_tm, 32, 400, 5e-2, 80, False)
mapped_fac_tm = barycentric_projection(fac_tm["plan"], Xt_tm)
mse_fac_tm, psnr_fac_tm = mse_and_psnr(mapped_fac_tm, Xt_tm)
all_results.append({
    "dataset": "Two Moons",
    "method": "Factorized",
    "gw_loss": fac_tm["loss"],
    "mse": mse_fac_tm,
    "psnr": psnr_fac_tm,
    "runtime": fac_tm["runtime"],
    "memory": mem_fac_tm,
})

plot_two_moons(Xs_tm, Xt_tm, mapped_reg_tm, mapped_fac_tm)
plot_transport_heatmaps(reg_tm["plan"], fac_tm["plan"], title_suffix="(Two Moons)")

# ---------------------- Dataset: MNIST → Chinese MNIST ---------------------- #
X_mnist, X_chinese = dataset_mnist_vs_chinese(n_per_class=30, image_size=28)
C1_img = build_cost_matrix(X_mnist)
C2_img = build_cost_matrix(X_chinese)
n_img = len(X_mnist)
p_img = np.full(n_img, 1.0 / n_img, dtype=np.float32)
q_img = np.full(len(X_chinese), 1.0 / len(X_chinese), dtype=np.float32)

reg_img, mem_reg_img = run_with_memory(regularized_gw, C1_img, C2_img, p_img, q_img, 2e-2)
loss_reg_img = gw_loss_numpy(C1_img, C2_img, reg_img["plan"], p_img, q_img)
mapped_reg_img = barycentric_projection(reg_img["plan"], X_chinese)
mse_reg_img, psnr_reg_img = mse_and_psnr(mapped_reg_img, X_chinese)
all_results.append({
    "dataset": "MNIST→Chinese",
    "method": "Regularized",
    "gw_loss": loss_reg_img,
    "mse": mse_reg_img,
    "psnr": psnr_reg_img,
    "runtime": reg_img["runtime"],
    "memory": mem_reg_img,
})

fac_img, mem_fac_img = run_with_memory(factorized_gw, C1_img, C2_img, p_img, q_img, 48, 300, 2e-2, 60, False)
mapped_fac_img = barycentric_projection(fac_img["plan"], X_chinese)
mse_fac_img, psnr_fac_img = mse_and_psnr(mapped_fac_img, X_chinese)
all_results.append({
    "dataset": "MNIST→Chinese",
    "method": "Factorized",
    "gw_loss": fac_img["loss"],
    "mse": mse_fac_img,
    "psnr": psnr_fac_img,
    "runtime": fac_img["runtime"],
    "memory": mem_fac_img,
})

plot_pca_embeddings(mapped_reg_img, mapped_fac_img, X_chinese)
plot_transport_heatmaps(reg_img["plan"], fac_img["plan"], title_suffix="(Images)")

show_digit_grid(X_mnist[:8], "MNIST nguồn (8 mẫu)")
show_digit_grid(mapped_reg_img[:8], "Ảnh MNIST sau Regularized GW")
show_digit_grid(mapped_fac_img[:8], "Ảnh MNIST sau Factorized GW")
show_digit_grid(X_chinese[:8], "Chinese MNIST mục tiêu")

# ----------------------------- BẢNG TỔNG HỢP ----------------------------- #
metrics_df = summarize_metrics(all_results)
metrics_df["runtime_ms"] = metrics_df["runtime_s"] * 1000.0
print("\n=== Bảng so sánh định lượng ===")
display(metrics_df)

plt.figure(figsize=(8, 4))
sns.barplot(data=metrics_df, x="dataset", y="runtime_ms", hue="method")
plt.title("So sánh thời gian chạy")
plt.ylabel("Runtime (ms)")
plt.show()

plt.figure(figsize=(8, 4))
sns.barplot(data=metrics_df, x="dataset", y="gw_loss", hue="method")
plt.title("So sánh GW loss")
plt.ylabel("GW loss")
plt.show()


# In[ ]:




