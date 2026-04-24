# ==================== FACTORIZED KPG-RL (Kết hợp KPG với Low-Rank OT) ====================
# Block này nên được thêm vào cuối Optimal_Transport.ipynb, SAU block Factorized GW
# Tái sử dụng: build_cost_matrix, gw_loss_torch, sinkhorn_projection, factorized_gw, regularized_gw, 
#              barycentric_projection, mse_and_psnr, run_with_memory, dataset_mnist_vs_chinese
# Phát triển mới: sinkhorn_projection_masked, factorized_kpg_rl

# === PHẦN 1: Import thư viện KPG-RL đã clone ===
import sys
sys.path.append("KPL_RL/KPG-RL")

from keypoint_guided_optimal_transport.keypoint_guided_OT import KeyPointGuidedOT
from keypoint_guided_optimal_transport.utils import guiding_matrix as kpg_guiding_matrix

# === PHẦN 2: Hàm mới - Sinkhorn với Mask (dựa trên ý tưởng KPG-RL) ===
def sinkhorn_projection_masked(K, p, q, M, n_iter=80, eps=1e-9):
    """Sinkhorn projection với mask constraint - ép keypoints match đúng."""
    K_masked = K * M + eps
    K_masked = torch.clamp(K_masked, min=eps)
    u = torch.ones_like(p)
    v = torch.ones_like(q)
    for _ in range(n_iter):
        u = p / torch.clamp(K_masked @ v, min=eps)
        v = q / torch.clamp(K_masked.T @ u, min=eps)
    return (u[:, None] * K_masked) * v[None, :]

# === PHẦN 3: Hàm mới - Build mask từ keypoints (dựa trên KPG-RL) ===
def build_kpg_mask(n, m, keypoints):
    """Xây dựng mask matrix M - keypoints chỉ match với nhau."""
    I = [kp[0] for kp in keypoints]
    J = [kp[1] for kp in keypoints]
    M = np.ones((n, m), dtype=np.float32)
    for i in I:
        M[i, :] = 0
    for j in J:
        M[:, j] = 0
    for src_idx, tgt_idx in keypoints:
        M[src_idx, tgt_idx] = 1
    return M

# === PHẦN 4: Hàm mới - Factorized KPG-RL (KẾT HỢP factorized_gw + KPG guidance) ===
def factorized_kpg_rl(C1, C2, Xs, Xt, p, q, keypoints, rank=32, iters=300, lr=2e-2, alpha=0.5):
    """
    Factorized KPG-RL: Kết hợp Low-Rank Factorization với Keypoint Guidance.
    
    Sử dụng:
    - Factorized GW đã có (T ≈ U @ V^T)
    - Mask matrix M từ keypoints (import từ KPG-RL)
    - Guiding matrix G từ thư viện KPG-RL
    
    Loss = α * GW_loss + (1-α) * <T⊙M, G>
    """
    n, m = len(Xs), len(Xt)
    
    # Build mask từ keypoints
    M = build_kpg_mask(n, m, keypoints)
    
    # Guiding matrix từ thư viện KPG-RL
    I = [kp[0] for kp in keypoints]
    J = [kp[1] for kp in keypoints]
    G = kpg_guiding_matrix(C1, C2, I, J, tau_s=0.1, tau_t=0.1)
    
    # Chuyển sang torch
    C1_t = torch.tensor(C1, dtype=torch.float32, device=DEVICE)
    C2_t = torch.tensor(C2, dtype=torch.float32, device=DEVICE)
    M_t = torch.tensor(M, dtype=torch.float32, device=DEVICE)
    G_t = torch.tensor(G, dtype=torch.float32, device=DEVICE)
    p_t = torch.tensor(p, dtype=torch.float32, device=DEVICE)
    q_t = torch.tensor(q, dtype=torch.float32, device=DEVICE)
    
    # Low-rank factors
    U = torch.nn.Parameter(0.1 * torch.randn(n, rank, device=DEVICE))
    V = torch.nn.Parameter(0.1 * torch.randn(m, rank, device=DEVICE))
    optimizer = torch.optim.Adam([U, V], lr=lr)
    
    best_loss, best_plan = float("inf"), None
    tic = time.perf_counter()
    
    for it in range(1, iters + 1):
        optimizer.zero_grad()
        
        # T = softplus(U) @ softplus(V)^T
        raw_plan = torch.matmul(F.softplus(U), F.softplus(V).t()) + 1e-6
        
        # Sinkhorn với mask
        T_t = sinkhorn_projection_masked(raw_plan, p_t, q_t, M_t, n_iter=60)
        
        # Combined loss
        gw_loss = gw_loss_torch(C1_t, C2_t, T_t, p_t, q_t)
        kpg_loss = torch.sum(M_t * G_t * T_t)
        loss = alpha * gw_loss + (1 - alpha) * kpg_loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_([U, V], max_norm=5.0)
        optimizer.step()
        
        loss_val = float(loss.detach().cpu())
        if loss_val < best_loss:
            best_loss = loss_val
            best_plan = T_t.detach().cpu().numpy()
        
        if it % 100 == 0:
            print(f"[Factorized KPG-RL] iter={it} loss={loss_val:.4f} (GW={float(gw_loss):.1f}, KPG={float(kpg_loss):.4f})")
    
    return {"plan": best_plan, "loss": best_loss, "runtime": time.perf_counter() - tic}

# === PHẦN 5: Tạo keypoints từ labels ===
def create_keypoints(labels_src, labels_tgt, n_per_class=2):
    """Tạo keypoints từ labels - mỗi class lấy n_per_class cặp."""
    keypoints = []
    for cls in np.unique(labels_src):
        src_idx = np.where(labels_src == cls)[0][:n_per_class]
        tgt_idx = np.where(labels_tgt == cls)[0][:n_per_class]
        for s, t in zip(src_idx, tgt_idx):
            keypoints.append((s, t))
    return keypoints

# === PHẦN 6: So sánh với baseline (dùng lại hàm có sẵn) ===
if __name__ == "__main__":
    print("="*60)
    print("SO SÁNH: Factorized KPG-RL vs các phương pháp khác")
    print("="*60)
    
    # Load data (tái sử dụng hàm có sẵn)
    X_mnist, X_chinese = dataset_mnist_vs_chinese(n_per_class=25)
    
    # Tạo labels cho keypoints
    labels_src = np.repeat(np.arange(1, 9), 25)[:len(X_mnist)]
    labels_tgt = np.repeat(np.arange(1, 9), 25)[:len(X_chinese)]
    
    # Cost matrices
    C1 = build_cost_matrix(X_mnist)
    C2 = build_cost_matrix(X_chinese)
    n = len(X_mnist)
    p = np.full(n, 1.0/n, dtype=np.float32)
    q = np.full(n, 1.0/n, dtype=np.float32)
    
    # Keypoints
    keypoints = create_keypoints(labels_src, labels_tgt, n_per_class=2)
    print(f"Số keypoints: {len(keypoints)}")
    
    # --- Regularized GW (baseline) ---
    print("\n[1] Regularized GW...")
    reg, mem_reg = run_with_memory(regularized_gw, C1, C2, p, q, 2e-2)
    loss_reg = gw_loss_numpy(C1, C2, reg["plan"], p, q)
    mapped_reg = barycentric_projection(reg["plan"], X_chinese)
    mse_reg, psnr_reg = mse_and_psnr(mapped_reg, X_chinese)
    print(f"   GW Loss: {loss_reg:.1f}, PSNR: {psnr_reg:.2f}, Runtime: {reg['runtime']:.2f}s")
    
    # --- Factorized GW (baseline) ---
    print("\n[2] Factorized GW...")
    fac, mem_fac = run_with_memory(factorized_gw, C1, C2, p, q, 48, 300, 2e-2, 60, False)
    mapped_fac = barycentric_projection(fac["plan"], X_chinese)
    mse_fac, psnr_fac = mse_and_psnr(mapped_fac, X_chinese)
    print(f"   GW Loss: {fac['loss']:.1f}, PSNR: {psnr_fac:.2f}, Runtime: {fac['runtime']:.2f}s")
    
    # --- KPG-RL (từ thư viện) ---
    print("\n[3] KPG-RL (thư viện)...")
    kgot = KeyPointGuidedOT()
    tic = time.perf_counter()
    plan_kpg = kgot.kpg_rl(p, q, X_mnist, X_chinese, keypoints, algorithm="linear_programming")
    runtime_kpg = time.perf_counter() - tic
    loss_kpg = gw_loss_numpy(C1, C2, plan_kpg, p, q)
    mapped_kpg = barycentric_projection(plan_kpg, X_chinese)
    mse_kpg, psnr_kpg = mse_and_psnr(mapped_kpg, X_chinese)
    print(f"   GW Loss: {loss_kpg:.1f}, PSNR: {psnr_kpg:.2f}, Runtime: {runtime_kpg:.2f}s")
    
    # --- Factorized KPG-RL (MỚI) ---
    print("\n[4] Factorized KPG-RL (MỚI)...")
    fkpg, mem_fkpg = run_with_memory(factorized_kpg_rl, C1, C2, X_mnist, X_chinese, p, q, keypoints, 48, 300, 2e-2, 0.5)
    mapped_fkpg = barycentric_projection(fkpg["plan"], X_chinese)
    mse_fkpg, psnr_fkpg = mse_and_psnr(mapped_fkpg, X_chinese)
    print(f"   GW Loss: {fkpg['loss']:.1f}, PSNR: {psnr_fkpg:.2f}, Runtime: {fkpg['runtime']:.2f}s")
    
    # --- Bảng tổng hợp ---
    print("\n" + "="*60)
    print("BẢNG SO SÁNH")
    print("="*60)
    print(f"{'Method':<20} {'GW Loss':<12} {'PSNR':<10} {'Runtime':<10}")
    print("-"*60)
    print(f"{'Regularized GW':<20} {loss_reg:<12.1f} {psnr_reg:<10.2f} {reg['runtime']:<10.2f}s")
    print(f"{'Factorized GW':<20} {fac['loss']:<12.1f} {psnr_fac:<10.2f} {fac['runtime']:<10.2f}s")
    print(f"{'KPG-RL':<20} {loss_kpg:<12.1f} {psnr_kpg:<10.2f} {runtime_kpg:<10.2f}s")
    print(f"{'Factorized KPG-RL':<20} {fkpg['loss']:<12.1f} {psnr_fkpg:<10.2f} {fkpg['runtime']:<10.2f}s")
