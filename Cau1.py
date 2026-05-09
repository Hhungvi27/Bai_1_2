"""
==================================================
  CAU 1 - Dao ham ma tran (Matrix Gradient)
==================================================
"""
 
import numpy as np  # Thu vien tinh toan ma tran
 
 
# ──────────────────────────────────────────────
#  CAU 1a: f(X) = trace(X^T . A . X)
#  Cong thuc gradient: nabla_f(X) = (A + A^T) . X
# ──────────────────────────────────────────────
 
print("=" * 50)
print("CAU 1a: f(X) = trace(X^T . A . X)")
print("=" * 50)
 
# Khai bao ma tran A (2x2)
A = np.array([[2, 3],
              [1, 2]], dtype=float)
 
# Khai bao ma tran X tai diem tinh gradient (2x3)
X = np.array([[3, -2,  1],
              [4,  0, -3]], dtype=float)
 
print("\nMa tran A =")
print(A)
 
# Buoc 1: Tinh chuyen vi A^T
A_T = A.T               # .T = lay chuyen vi (hang <-> cot)
print("\nA^T =")
print(A_T)
 
# Buoc 2: Tinh A + A^T
A_plus_AT = A + A_T     # Cong tung phan tu tuong ung
print("\nA + A^T =")
print(A_plus_AT)
 
# Buoc 3: Tinh gradient = (A + A^T) . X
grad = np.dot(A_plus_AT, X)   # np.dot = nhan ma tran
print("\nX =")
print(X)
print("\nGradient f(X) = (A + A^T).X =")
print(grad)
 
 
# ──────────────────────────────────────────────
#  CAU 1b: f(X) = det(X)
#  Cong thuc gradient: nabla_f(X)_ij = Cofactor C_ij
#  C_ij = (-1)^(i+j) * det(ma tran con bo hang i cot j)
# ──────────────────────────────────────────────
 
print("\n" + "=" * 50)
print("CAU 1b: f(X) = det(X)")
print("=" * 50)
 
# Khai bao ma tran X (3x3)
X_b = np.array([[ 1,  0,  1],
                [-1, -1, -1],
                [ 7,  5,  9]], dtype=float)
 
print("\nMa tran X =")
print(X_b)
 
# Kiem tra: tinh dinh thuc
det = np.linalg.det(X_b)       # Ham tinh dinh thuc
print(f"\ndet(X) = {det:.2f}")
 
# Tinh ma tran gradient (= ma tran cac cofactor)
n      = X_b.shape[0]          # So hang = 3
grad_b = np.zeros((n, n))      # Tao ma tran 3x3 toan so 0
 
for i in range(n):             # Duyet tung hang
    for j in range(n):         # Duyet tung cot
 
        # Xoa hang i va cot j de lay ma tran con
        sub = np.delete(
                  np.delete(X_b, i, axis=0),  # Xoa hang i
                  j, axis=1                    # Xoa cot j
              )
 
        # Cofactor = dau x dinh thuc ma tran con
        grad_b[i, j] = ((-1) ** (i + j)) * np.linalg.det(sub)
 
print("\nGradient f(X) = Ma tran Cofactor =")
print(grad_b)