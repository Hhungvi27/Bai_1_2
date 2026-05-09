"""
==================================================
  CAU 2 - Chuan Frobenius & Tri / Vec-to rieng
==================================================
"""
 
import numpy as np  # Thu vien tinh toan ma tran
 
 
# ──────────────────────────────────────────────
#  CAU 2a: So sanh ||B - A||_F  va  ||C - A||_F
#  Chuan Frobenius: ||M||_F = sqrt(tong binh phuong moi phan tu)
# ──────────────────────────────────────────────
 
print("=" * 50)
print("CAU 2a: So sanh khoang cach Frobenius")
print("=" * 50)
 
# Khai bao 3 ma tran A, B, C (deu 2x3)
A = np.array([[-1,  0,  3],
              [ 2, -1,  3]], dtype=float)
 
B = np.array([[ 2,  1,  3],
              [-1,  1, -1]], dtype=float)
 
C = np.array([[3, 2, 1],
              [1, 3, 2]], dtype=float)
 
print("\nA ="); print(A)
print("\nB ="); print(B)
print("\nC ="); print(C)
 
# Tinh hieu ma tran
diff_BA = B - A    # Hieu B - A (tru tung phan tu)
diff_CA = C - A    # Hieu C - A
 
print("\nB - A ="); print(diff_BA)
print("\nC - A ="); print(diff_CA)
 
# Tinh chuan Frobenius
# np.linalg.norm(M, 'fro') = sqrt(sum of M_ij^2)
norm_BA = np.linalg.norm(diff_BA, 'fro')
norm_CA = np.linalg.norm(diff_CA, 'fro')
 
print(f"\n||B - A||_F = sqrt({int(norm_BA**2)}) ~ {norm_BA:.4f}")
print(f"||C - A||_F = sqrt({int(norm_CA**2)}) ~ {norm_CA:.4f}")
 
# Ket luan
if norm_BA < norm_CA:
    print("\n=> B gan A hon  (||B-A|| < ||C-A||)")
elif norm_CA < norm_BA:
    print("\n=> C gan A hon  (||C-A|| < ||B-A||)")
else:
    print("\n=> B va C cach deu A")
 
 
# ──────────────────────────────────────────────
#  CAU 2b: f(x,y,z) = (y, x, z)
#  Tim tri rieng lambda va vec-to rieng v thoa A.v = lambda.v
# ──────────────────────────────────────────────
 
print("\n" + "=" * 50)
print("CAU 2b: Tri rieng & vec-to rieng cua f(x,y,z)=(y,x,z)")
print("=" * 50)
 
# Xay dung ma tran bieu dien phep bien doi:
#   f(1,0,0) = (0,1,0)  -> cot 1
#   f(0,1,0) = (1,0,0)  -> cot 2
#   f(0,0,1) = (0,0,1)  -> cot 3
A_f = np.array([[0, 1, 0],
                [1, 0, 0],
                [0, 0, 1]], dtype=float)
 
print("\nMa tran bieu dien A_f =")
print(A_f)
 
# Tinh tri rieng va vec-to rieng
# eigenvalues : mang cac tri rieng lambda
# eigenvectors: ma tran, moi COT la 1 vec-to rieng tuong ung
eigenvalues, eigenvectors = np.linalg.eig(A_f)
 
print("\n--- Ket qua ---")
for i in range(len(eigenvalues)):           # Duyet qua tung cap (lambda, v)
    lam = eigenvalues[i]                    # Tri rieng thu i
    vec = eigenvectors[:, i]               # Vec-to rieng thu i (lay cot i)
    vec_rounded = np.round(vec, 4)          # Lam tron de de doc
 
    print(f"\n  lambda_{i+1} = {lam:.1f}")
    print(f"  v_{i+1}      = {vec_rounded}")
 
    # Kiem tra: A.v phai = lambda.v
    check = np.allclose(np.dot(A_f, vec), lam * vec)
    print(f"  Kiem tra A.v = lambda.v : {'OK - Dung' if check else 'FAIL - Sai'}")
 
print("\nGhi chu: NumPy tra vec-to da chuan hoa (do dai = 1)")
print("  v = [0.7071, 0.7071, 0] tuong duong [1, 1, 0] (cung huong)")
 