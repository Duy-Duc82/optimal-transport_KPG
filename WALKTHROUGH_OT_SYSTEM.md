# 📚 Tổng Quan Hệ Thống Optimal Transport cho Machine Learning

## Mục Lục
1. [Tổng quan kiến trúc](#tổng-quan-kiến-trúc)
2. [Notebook chính: Optimal_Transport.ipynb](#notebook-chính)
3. [Thư viện KPG-RL (Keypoint-Guided Optimal Transport)](#thư-viện-kpg-rl)
4. [Các phương pháp Regularization](#các-phương-pháp-regularization)
5. [Các phương pháp Factorization](#các-phương-pháp-factorization)
6. [Workflow và Pipeline](#workflow-và-pipeline)

---

## 1. Tổng Quan Kiến Trúc

```
c:\code\Optimal_trans\
├── Optimal_Transport.ipynb          # Notebook chính (3000+ dòng code)
├── KPL_RL/
│   └── KPG-RL/                       # Thư viện KPG-RL từ NeurIPS
│       ├── keypoint_guided_optimal_transport/
│       │   ├── keypoint_guided_OT.py  # Class chính KeyPointGuidedOT
│       │   ├── sinkhorn.py            # Thuật toán Sinkhorn-Knopp
│       │   ├── linearprog.py          # Linear Programming solver
│       │   ├── optim.py               # Conditional Gradient optimizer
│       │   ├── KPG_GW.py              # Gromov-Wasserstein implementation
│       │   ├── partial_OT.py          # Partial Optimal Transport
│       │   └── utils.py               # Utility functions
│       ├── HDA/                       # Heterogeneous Domain Adaptation
│       ├── UDA/                       # Unsupervised Domain Adaptation
│       └── Examples_of_KPG_OT.py      # Ví dụ sử dụng
├── data/mnist/                        # MNIST dataset
├── chinese_mnist/                     # Chinese MNIST dataset
└── archive.zip                        # Chinese MNIST archive
```

---

## 2. Notebook Chính: Optimal_Transport.ipynb

### 2.1 Các Phần Chính

| Phần | Nội dung | Dòng code ước tính |
|------|----------|-------------------|
| **OT Entropy Regularization** | Baseline với Two Moons dataset | ~100 |
| **Laplacian Regularization** | Bảo toàn cấu trúc cục bộ | ~80 |
| **Linear Programming OT** | Giải OT bằng LP | ~70 |
| **Lý thuyết OT** | Giải thích toán học chi tiết | ~200 (markdown) |
| **KPG-RL Implementation** | Keypoint-guided OT | ~200 |
| **MBP (Manifold Barycentric Projection)** | WGAN-GP + Transport Net | ~300 |
| **Partial OT** | OT với dummy points | ~150 |
| **MNIST → Chinese MNIST** | Domain Adaptation thực tế | ~400 |
| **Factorized Gromov-Wasserstein** | Low-rank approximation | ~400 |

### 2.2 Các Thuật Toán Được Triển Khai

#### a) Sinkhorn-Knopp Algorithm
```python
def sinkhorn_knopp(a, b, C, reg, numIter=1000, tol=1e-9):
    K = np.exp(-C / reg)
    u = np.ones_like(a)
    v = np.ones_like(b)
    for _ in range(numIter):
        u = a / (K @ v)
        v = b / (K.T @ u)
    return np.diag(u) @ K @ np.diag(v)
```

#### b) Generalized Conditional Gradient (GCG)
```python
def generalized_conditional_gradient(f_grad, g_func, B_proj, gamma0, eta, lam):
    gamma = gamma0
    for k in range(max_iter):
        grad_f = f_grad(gamma)
        gamma_star = B_proj(grad_f, lam)  # Sinkhorn projection
        delta_gamma = gamma_star - gamma
        # Line search và cập nhật gamma
```

### 2.3 Công Thức Toán Học Quan Trọng

#### Bài toán OT cơ bản (Kantorovich):
$$\gamma_0 = \arg\min_{\gamma \in \mathcal{B}} \langle \gamma, C \rangle_F$$

#### OT với Entropy Regularization:
$$\gamma^{\lambda}_0 = \arg\min_{\gamma \in \mathcal{B}} \langle \gamma, C \rangle_F + \lambda \Omega_s(\gamma)$$

với $\Omega_s(\gamma) = \sum_{i,j} \gamma(i,j) \log \gamma(i,j)$

#### Laplacian Regularization:
$$\Omega_c(\gamma) = \text{Tr}(X_t^\top \gamma^\top L_s \gamma X_t)$$

---

## 3. Thư Viện KPG-RL (Keypoint-Guided Optimal Transport)

> **Nguồn**: [NeurIPS Paper](https://openreview.net/forum?id=m6DJxSuKuqF)

### 3.1 Ý Tưởng Chính

KPG-RL sử dụng một số **keypoints đã được annotate** để hướng dẫn việc matching các điểm còn lại:

1. **Mask-based transport plan**: Ma trận mask $M$ ép buộc keypoints chỉ match với nhau
2. **Relation modeling**: Sử dụng Jensen-Shannon divergence để đo quan hệ giữa các điểm

### 3.2 Class Chính: `KeyPointGuidedOT`

```python
class KeyPointGuidedOT:
    def kpg_rl(self, p, q, xs, xt, K, ...):
        """KPG-RL cơ bản với relation learning"""
        
    def kpg_rl_kp(self, p, q, xs, xt, K, alpha, ...):
        """KPG-RL + Direct cost matrix"""
        
    def kpg_rl_gw(self, p, q, xs, xt, K, alpha, ...):
        """KPG-RL + Gromov-Wasserstein"""
        
    def partial_kpg_rl(self, p, q, xs, xt, K, s, ...):
        """Partial KPG-RL với mass ratio s"""
```

### 3.3 Guiding Matrix

```python
def guiding_matrix(C1, C2, I, J, tau_s=0.1, tau_t=0.1):
    C1_kp = C1[:, I]  # Cost từ source đến keypoints
    C2_kp = C2[:, J]  # Cost từ target đến keypoints
    Rs = softmax_matrix(-2*C1_kp / tau_s)  # Relation vector source
    Rt = softmax_matrix(-2*C2_kp / tau_t)  # Relation vector target
    S = JS_matrix(Rs, Rt)  # Jensen-Shannon divergence
    return S
```

### 3.4 Mask Matrix

```python
M = np.ones_like(G)
M[I, :] = 0   # Keypoint sources chỉ match với target keypoints
M[:, J] = 0   # Keypoint targets chỉ match với source keypoints
M[I, J] = 1   # Cho phép keypoint-keypoint matching
```

---

## 4. Các Phương Pháp Regularization

### 4.1 Entropy Regularization

- **Mục đích**: Làm mượt (smooth) transport plan
- **Công thức**: $\Omega_s(\gamma) = \sum_{i,j} \gamma(i,j) \log \gamma(i,j)$
- **Thuật toán giải**: Sinkhorn-Knopp

### 4.2 Laplacian Regularization

- **Mục đích**: Bảo toàn cấu trúc cục bộ (local structure)
- **Công thức**: $\Omega_c(\gamma) = \text{Tr}(X_t^\top \gamma^\top L_s \gamma X_t)$
- **Ưu điểm**: Các điểm gần nhau trong source sẽ được map gần nhau trong target

### 4.3 Group-Sparsity Regularization (1-2 norm)

- **Mục đích**: Mỗi điểm target chỉ nhận mass từ source cùng class
- **Công thức**: $\Omega_c(\gamma) = \sum_j \sum_{cl} \| \gamma(I_{cl}, j) \|_2$
- **Ứng dụng**: Domain adaptation có giám sát

### 4.4 Semi-supervised Regularization

- **Công thức**: $\Omega_{semi}(\gamma) = \langle \gamma, M \rangle$
- **M(i,j)**: $+\infty$ nếu $y_s^i \neq y_t^j$, $0$ otherwise

---

## 5. Các Phương Pháp Factorization

### 5.1 Factorized Gromov-Wasserstein (Low-Rank OT)

#### Ý tưởng:
Xấp xỉ transport plan $T$ bằng phân rã hạng thấp: $T \approx U V^\top$

#### Implementation:
```python
def factorized_gw(C1, C2, p, q, rank=32, iters=400):
    U = torch.nn.Parameter(0.1 * torch.randn(n, rank))
    V = torch.nn.Parameter(0.1 * torch.randn(m, rank))
    
    for it in range(iters):
        U_pos = F.softplus(U)
        V_pos = F.softplus(V)
        raw_plan = U_pos @ V_pos.T
        T = sinkhorn_projection(raw_plan, p, q)
        loss = gw_loss_torch(C1, C2, T, p, q)
        loss.backward()
```

#### So sánh với Regularized GW:

| Metric | Regularized GW | Factorized GW |
|--------|---------------|---------------|
| Memory | $O(n^2)$ | $O(nr)$ với $r$ = rank |
| Speed | Chậm hơn | Nhanh hơn |
| Accuracy | Chính xác | Xấp xỉ |

### 5.2 Manifold Barycentric Projection (MBP)

#### Pipeline:
1. **OT Plan**: Tính $\gamma$ từ source → target
2. **Barycentric Projection**: $\hat{x}_s = \gamma \cdot X_t / \sum_j \gamma_{ij}$
3. **MBP Network**: Train neural network để project lên manifold
4. **WGAN-GP**: Adversarial training để đảm bảo distribution matching

```python
class MBPNet(nn.Module):
    def forward(self, x):
        return self.net(x)

# Training objective:
loss = λ * MSE(MBP(x), barycentric_proj) - D(MBP(x)).mean()
```

---

## 6. Workflow và Pipeline

### 6.1 Domain Adaptation Pipeline

```mermaid
graph TD
    A[Source Data] --> B[Encoder]
    C[Target Data] --> B
    B --> D[Compute OT Plan γ]
    D --> E[Barycentric Projection]
    E --> F[MBP Network]
    F --> G[Decoder]
    G --> H[Reconstructed Target]
    
    D --> I[Keypoint Guidance]
    I --> D
```

### 6.2 Các Bước Thực Hiện

1. **Chuẩn bị dữ liệu**:
   - Load source domain (MNIST)
   - Load target domain (Chinese MNIST)
   - Chọn keypoints (paired samples)

2. **Tính Guiding Matrix**:
   - Tính relation vectors $R_s, R_t$
   - Tính cost matrix bằng JS divergence

3. **Giải OT**:
   - Linear Programming hoặc Sinkhorn
   - Áp dụng mask matrix cho keypoints

4. **Transport Samples**:
   - Barycentric projection
   - Hoặc MBP network

5. **Đánh giá**:
   - MSE, PSNR
   - FID score
   - Classification accuracy

---

## 7. Datasets Được Sử Dụng

### 7.1 Synthetic
- **Two Moons**: 2D dataset với rotation transform

### 7.2 Real-world
- **MNIST**: Chữ số viết tay (28x28)
- **Chinese MNIST**: Chữ số Trung Quốc (一二三四五六七八九十)

### 7.3 Keypoint Mapping
```python
# MNIST digit → Chinese MNIST code
digit_to_code = {
    1: 2 (一), 2: 3 (二), 3: 4 (三), 
    4: 5 (四), 5: 6 (五), 6: 7 (六), 
    7: 8 (七), 8: 9 (八)
}
```

---

## 8. Kết Luận

Hệ thống này triển khai đầy đủ các phương pháp Optimal Transport tiên tiến:

| Phương pháp | Supervised | Unsupervised | Semi-supervised |
|-------------|:----------:|:------------:|:---------------:|
| Entropy OT | ✓ | ✓ | ✓ |
| Laplacian OT | ✓ | ✓ | ✗ |
| Group-Sparse OT | ✓ | ✗ | ✗ |
| KPG-RL | ✗ | ✓ | ✓ |
| Factorized GW | ✓ | ✓ | ✓ |
| MBP | ✓ | ✓ | ✓ |

> **Điểm mạnh của hệ thống**: 
> - Kết hợp lý thuyết OT cổ điển với deep learning
> - Hỗ trợ cả supervised và unsupervised domain adaptation
> - Có thể mở rộng cho large-scale data với low-rank approximation
