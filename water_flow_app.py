import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st

st.set_page_config(
    page_title="Matrix Algebra Portfolio - Water Flow",
    page_icon="💧",
    layout="wide",
)

A = np.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, -1.0, -1.0, -1.0],
        [0.0, 1.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ]
)

NODE_NAMES = [
    "S1 (West Source)",
    "S2 (Main Tank)",
    "S3 (North Reservoir)",
    "S4 (Central Branch)",
    "S5 (East Well)",
]

PIPE_LIST = [
    ("x1", 0, 1, "S1 -> S2"),
    ("x2", 2, 3, "S3 -> S4"),
    ("x3", 3, 1, "S4 -> S2"),
    ("x4", 2, 1, "S3 -> S2"),
    ("x5", 4, 1, "S5 -> S2"),
]

B_CONSISTENT = np.array([40.0, -110.0, 50.0, -10.0, 30.0])
B_INCONSISTENT = np.array([40.0, -100.0, 50.0, -10.0, 30.0])


def compute_rref(mat):
    M = mat.astype(float).copy()
    rows, cols = M.shape
    pivot_cols = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = r + int(np.argmax(np.abs(M[r:, c])))
        if abs(M[piv, c]) <= 1e-10:
            continue
        M[[r, piv]] = M[[piv, r]]
        M[r] = M[r] / M[r, c]
        for i in range(rows):
            if i != r and abs(M[i, c]) > 1e-10:
                M[i] -= M[i, c] * M[r]
        pivot_cols.append(c)
        r += 1
    M[np.abs(M) < 1e-10] = 0.0
    return M, pivot_cols


def compute_lu(mat):
    n = mat.shape[0]
    U = mat.astype(float).copy()
    L = np.eye(n)
    P = np.eye(n)
    notes = []

    for k in range(n):
        if abs(U[k, k]) <= 1e-10:
            swap_row = None
            for i in range(k + 1, n):
                if abs(U[i, k]) > 1e-10:
                    swap_row = i
                    break
            if swap_row is not None:
                notes.append(
                    f"Zero pivot at position ({k+1},{k+1}), so row {k+1} was swapped with row {swap_row+1}."
                )
                U[[k, swap_row]] = U[[swap_row, k]]
                P[[k, swap_row]] = P[[swap_row, k]]
                if k > 0:
                    L[[k, swap_row], :k] = L[[swap_row, k], :k]
            else:
                notes.append(
                    f"Zero pivot at U[{k+1},{k+1}] = 0 (the matrix is singular, det(A) = 0)."
                )
                continue

        for i in range(k + 1, n):
            multiplier = U[i, k] / U[k, k]
            L[i, k] = multiplier
            U[i, k:] -= multiplier * U[k, k:]

    U[np.abs(U) < 1e-10] = 0.0
    return P, L, U, notes


def t_bounds(b_vec):
    return max(0.0, -b_vec[3]), b_vec[2]


def flow_from_t(b_vec, t):
    return np.array([b_vec[0], t, t + b_vec[3], b_vec[2] - t, b_vec[4]])


def format_matrix(M):
    return np.array2string(np.round(M, 4), precision=4, suppress_small=True)


def draw_network(x_vec, b_vec, title):
    positions = {
        0: (0.0, 2.2),
        1: (2.2, 1.0),
        2: (1.0, 2.3),
        3: (1.0, 0.2),
        4: (3.4, 2.2),
    }

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    for i, (name, u, v, route) in enumerate(PIPE_LIST):
        flow = x_vec[i]
        x0, y0 = positions[u]
        x1, y1 = positions[v]
        color = "#2a78d6" if flow >= 0 else "#d95926"
        width = max(1.8, min(5.5, abs(flow) / 10.0))

        ax.plot([x0, x1], [y0, y1], color=color, linewidth=width, zorder=1)
        ax.annotate(
            "",
            xy=(x0 + 0.68 * (x1 - x0), y0 + 0.68 * (y1 - y0)),
            xytext=(x0 + 0.42 * (x1 - x0), y0 + 0.42 * (y1 - y0)),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2, mutation_scale=16),
            zorder=2,
        )

        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        shift_y = 0.14 if i != 2 else -0.18
        shift_x = 0.16 if i == 1 else 0.0
        ax.text(
            mx + shift_x,
            my + shift_y,
            f"{name} = {flow:.1f}",
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=color, alpha=0.92),
            zorder=5,
        )

    for i in range(5):
        px, py = positions[i]
        b = b_vec[i]
        node_color = "#1baf7a" if b > 0 else "#d95926" if b < 0 else "#64748b"
        ax.scatter(px, py, s=850, color=node_color, edgecolors="#0f172a", linewidths=2, zorder=3)
        ax.text(px, py, f"S{i+1}", ha="center", va="center", color="white", fontweight="bold", fontsize=11, zorder=4)
        dy = 0.36 if i in (0, 2, 4) else -0.38
        label = f"+{b:.1f} L/s" if b > 0 else f"{b:.1f} L/s"
        ax.text(px, py + dy, f"{NODE_NAMES[i]}\n({label})", ha="center", va="center", fontsize=8.5, color="#1e293b")

    legend = [
        mpatches.Patch(color="#1baf7a", label="Water In (+b)"),
        mpatches.Patch(color="#d95926", label="Water Out (-b)"),
        mpatches.Patch(color="#2a78d6", label="Normal Pipe Flow"),
    ]
    ax.legend(handles=legend, loc="lower left", fontsize=8.5)
    ax.set_xlim(-0.7, 4.1)
    ax.set_ylim(-0.6, 3.0)
    ax.set_title(title, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    return fig


st.title("💧 Water Flow Linear System Dashboard (NumPy + Matplotlib + Streamlit)")
st.caption("Undergraduate Program in Artificial Intelligence • Odd Semester 2026/2027 • Topic 2: 5×5 Water Pipe Network")

with st.sidebar:
    st.header("Data Settings")
    choice = st.radio(
        "Choose vector b:",
        [
            "Normal Data (Consistent)",
            "Data with a Mismatch (Inconsistent)",
            "Enter Your Own Values",
        ],
    )

    if choice == "Normal Data (Consistent)":
        b_active = B_CONSISTENT.copy()
    elif choice == "Data with a Mismatch (Inconsistent)":
        b_active = B_INCONSISTENT.copy()
    else:
        b1 = st.number_input("b1 (Node 1)", value=40.0, step=5.0)
        b2 = st.number_input("b2 (Node 2)", value=-110.0, step=5.0)
        b3 = st.number_input("b3 (Node 3)", value=50.0, step=5.0)
        b4 = st.number_input("b4 (Node 4)", value=-10.0, step=5.0)
        b5 = st.number_input("b5 (Node 5)", value=30.0, step=5.0)
        b_active = np.array([b1, b2, b3, b4, b5])

    st.divider()
    st.write(f"Sum of b = **{b_active.sum():.2f} L/s**")
    if abs(b_active.sum()) < 1e-8:
        st.success("Consistent (water in = water out)")
    else:
        st.warning("Inconsistent (water in != water out)")

U_svd, s_svd, Vt_svd = np.linalg.svd(A)
A_pinv = np.linalg.pinv(A)
x_pinv = A_pinv @ b_active
rank_A = int(np.linalg.matrix_rank(A))
rank_Ab = int(np.linalg.matrix_rank(np.column_stack([A, b_active])))
consistent = rank_A == rank_Ab

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Network Diagram & Linear System",
        "2. Tasks 1-3 (Columns, Null, Min Norm)",
        "3. Task 4 (Least Squares & Residual)",
        "4. Tasks 5-6 (Eigen & Transformation)",
        "5. Task 7 (LU, SVD, Sparse)",
    ]
)

with tab1:
    col_left, col_right = st.columns([1.25, 1.0])
    with col_left:
        st.subheader("Water Flow Visualization")
        if consistent:
            t_min, t_max = t_bounds(b_active)
            if t_min <= t_max:
                t_value = st.slider(
                    "Slide parameter t (flow in pipe x2):",
                    min_value=float(t_min),
                    max_value=float(t_max),
                    value=float(np.clip(x_pinv[1], t_min, t_max)),
                    step=1.0,
                )
            else:
                st.warning("No value of t makes all pipe flows ≥ 0.")
                t_value = float(x_pinv[1])
            x_shown = flow_from_t(b_active, t_value)
            fig_pipes = draw_network(x_shown, b_active, f"Water Flow at t = {t_value:.1f} L/s")
        else:
            x_shown = x_pinv
            fig_pipes = draw_network(x_shown, b_active, "Estimated Flow (Least Squares)")
        st.pyplot(fig_pipes)
        plt.close(fig_pipes)

    with col_right:
        st.subheader("Matrix A and Vector b")
        st.code(f"A =\n{format_matrix(A)}\n\nb = {b_active}")
        st.write(f"- **det(A)** = `{np.linalg.det(A):.4f}` (singular)")
        st.write(f"- **rank(A)** = `{rank_A}` | **rank([A | b])** = `{rank_Ab}`")
        st.write("- **System status:** " + ("Consistent" if consistent else "Inconsistent"))

        st.subheader("Flow in Each Pipe")
        table_rows = []
        for i, (name, u, v, route) in enumerate(PIPE_LIST):
            table_rows.append(
                {
                    "Pipe": name,
                    "Route": route,
                    "Flow (L/s)": round(float(x_shown[i]), 4),
                    "Status": "Normal (>=0)" if x_shown[i] >= -1e-9 else "Reversed (<0)",
                }
            )
        st.table(table_rows)

with tab2:
    st.subheader("Task 1: Linearly Dependent Columns, Rank, and Column Space Basis")
    R_rref, piv_cols = compute_rref(A)
    c1, c2 = st.columns(2)
    with c1:
        st.write("RREF of matrix A:")
        st.code(format_matrix(R_rref))
    with c2:
        st.info(
            "- Pivot columns: **a1, a2, a3, a5**\n"
            "- Column relation: **a4 = a2 + a3** (so the columns are linearly dependent)\n"
            f"- **rank(A) = {rank_A}**, **dimension of column space = {rank_A}**\n"
            "- Column space basis: **{a1, a2, a3, a5}**"
        )

    st.divider()
    st.subheader("Task 2: Consistency Condition, Null Space, and Bounds on Parameter t")
    st.write(
        "All rows of matrix A add up to zero, so the consistency condition rank([A|b]) = rank(A) is "
        "**b1 + b2 + b3 + b4 + b5 = 0** (total water in = total water out)."
    )
    st.write(
        "The null space basis is **n = [0, 1, 1, -1, 0]ᵀ**, which means water circulates around the S2-S3-S4 triangle loop."
    )
    if consistent:
        tmin, tmax = t_bounds(b_active)
        st.success(
            f"General solution: x = [{b_active[0]:.1f}, 0, {b_active[3]:.1f}, {b_active[2]:.1f}, {b_active[4]:.1f}]ᵀ + t·[0, 1, 1, -1, 0]ᵀ | "
            f"Feasible parameter range: **{tmin:.1f} <= t <= {tmax:.1f} L/s**"
        )

    st.divider()
    st.subheader("Task 3: Vector Orthogonal to the Rows of A & Minimum Norm Solution")
    n_vec = np.array([0.0, 1.0, 1.0, -1.0, 0.0])
    st.write("Dot product of every row of A with the null space vector n = [0, 1, 1, -1, 0]ᵀ:")
    st.code(f"A @ n = {A @ n_vec}  (all 0, meaning they are orthogonal)")

    if consistent:
        t_min_norm = (b_active[2] - b_active[3]) / 3.0
        tmin, tmax = t_bounds(b_active)
        t_grid = np.linspace(min(tmin, t_min_norm) - 5, max(tmax, t_min_norm) + 5, 200)
        norm_vals = [np.linalg.norm(flow_from_t(b_active, t)) for t in t_grid]

        fig_norm, ax_norm = plt.subplots(figsize=(6.5, 3.5))
        ax_norm.plot(t_grid, norm_vals, color="#2a78d6", linewidth=2, label="||x(t)||")
        ax_norm.scatter([t_min_norm], [np.linalg.norm(x_pinv)], color="#d95926", s=70, zorder=5, label=f"Minimum (t={t_min_norm:.2f})")
        ax_norm.grid(True, linestyle="--", alpha=0.4)
        ax_norm.set_xlabel("Parameter t (L/s)")
        ax_norm.set_ylabel("Vector length ||x(t)||")
        ax_norm.set_title("Length of the Solution Vector ||x(t)||", fontweight="bold")
        ax_norm.legend()
        plt.tight_layout()

        col_n1, col_n2 = st.columns([1.3, 1.0])
        col_n1.pyplot(fig_norm)
        plt.close(fig_norm)
        col_n2.write("Minimum norm solution:")
        col_n2.code(f"x_min = {np.round(x_pinv, 4)}\n||x_min|| = {np.linalg.norm(x_pinv):.4f}")

with tab3:
    st.subheader("Task 4: Inconsistent Data, Least Squares & Residual")
    b_ls = B_INCONSISTENT if consistent else b_active
    x_ls = A_pinv @ b_ls
    Ax_ls = A @ x_ls
    residual = b_ls - Ax_ls

    col_ls1, col_ls2 = st.columns(2)
    with col_ls1:
        st.write("Inconsistent data b':")
        st.code(f"b' = {b_ls}\nSum of b' = {b_ls.sum():.1f} (!= 0)")
        st.write("Least squares solution:")
        st.code(f"x_hat = {np.round(x_ls, 4)}")
        st.metric("Residual Norm ||r||", f"{np.linalg.norm(residual):.4f}")
    with col_ls2:
        st.write("Estimate Ax̂ and the leftover (residual r = b' - Ax̂):")
        st.code(
            f"A @ x_hat = {np.round(Ax_ls, 4)}\n"
            f"residual  = {np.round(residual, 4)}\n"
            f"Check A^T @ r = {np.round(A.T @ residual, 8)}"
        )

with tab4:
    st.subheader("Task 5: Eigenvalues, Eigenvectors & Diagonalization (A = P D P⁻¹)")
    P_eig = np.array(
        [
            [0, 0, 1, 0, 0],
            [1, 0, 0, 1, 0],
            [1, 1, 0, 1, 1],
            [-1, -1, 0, 0, 1],
            [0, 0, -1, -2, -2],
        ],
        dtype=float,
    )
    D_eig = np.diag([0.0, -1.0, 1.0, 1.0, 1.0])
    P_inv = np.linalg.inv(P_eig)
    error = np.max(np.abs(P_eig @ D_eig @ P_inv - A))

    ce1, ce2, ce3 = st.columns(3)
    with ce1:
        st.write("Matrix P:")
        st.code(format_matrix(P_eig))
    with ce2:
        st.write("Matrix D:")
        st.code(format_matrix(D_eig))
    with ce3:
        st.write("Matrix P⁻¹:")
        st.code(format_matrix(P_inv))
    st.success(f"Check P @ D @ P⁻¹ - A: maximum difference = {error:.2e}")

    st.divider()
    st.subheader("Task 6: Linear Transformation T(x) = Ax, Kernel, Range & Rank-Nullity")
    c_in = st.columns(5)
    x_test = np.array(
        [
            c_in[0].number_input("x1", value=40.0, step=5.0, key="tx1"),
            c_in[1].number_input("x2", value=20.0, step=5.0, key="tx2"),
            c_in[2].number_input("x3", value=10.0, step=5.0, key="tx3"),
            c_in[3].number_input("x4", value=30.0, step=5.0, key="tx4"),
            c_in[4].number_input("x5", value=30.0, step=5.0, key="tx5"),
        ]
    )
    y_test = A @ x_test
    st.code(f"T(x) = A @ x = {np.round(y_test, 4)}  (sum = {y_test.sum():.4f})")
    st.info("Rank-Nullity Theorem: rank(T) + nullity(T) = 4 + 1 = 5.")

with tab5:
    st.subheader("Task 7: LU Decomposition and Zero Pivots")
    P_lu, L_lu, U_lu, notes = compute_lu(A)
    for item in notes:
        st.warning(item)
    cl1, cl2, cl3 = st.columns(3)
    with cl1:
        st.write("Matrix P:")
        st.code(format_matrix(P_lu))
    with cl2:
        st.write("Matrix L:")
        st.code(format_matrix(L_lu))
    with cl3:
        st.write("Matrix U:")
        st.code(format_matrix(U_lu))
    st.caption(f"Check max|P@A - L@U| = {np.max(np.abs(P_lu @ A - L_lu @ U_lu)):.2e}")

    st.divider()
    st.subheader("Singular Values (SVD) and Pseudoinverse A⁺")
    st.write(f"Singular values: {np.round(s_svd, 4)}")
    cs1, cs2 = st.columns(2)
    with cs1:
        st.write("Matrix U:")
        st.code(format_matrix(U_svd))
    with cs2:
        st.write("Matrix Vᵀ:")
        st.code(format_matrix(Vt_svd))
    st.write("Pseudoinverse Matrix A⁺:")
    st.code(format_matrix(A_pinv))

    st.divider()
    st.subheader("Matrix Sparsity & Storage Size")
    nnz = int(np.count_nonzero(A))
    total_el = A.size
    n_sim = st.slider("Simulate an N×N matrix size:", 5, 2000, 5, step=5)
    nnz_sim = 2 * n_sim
    dense_bytes = n_sim * n_sim * 8
    coo_bytes = nnz_sim * (4 + 4 + 8)
    csr_bytes = nnz_sim * 8 + nnz_sim * 4 + (n_sim + 1) * 4

    st.write(f"The 5×5 matrix has **{nnz} nonzero values** and **{total_el - nnz} zeros** (sparsity **{(1 - nnz/total_el)*100:.0f}%**).")
    st.table(
        [
            {"Format": "Regular / Dense", f"Memory at N={n_sim} (Bytes)": dense_bytes, "Savings (%)": 0.0},
            {"Format": "Sparse COO", f"Memory at N={n_sim} (Bytes)": coo_bytes, "Savings (%)": round((1 - coo_bytes / dense_bytes) * 100, 2)},
            {"Format": "Sparse CSR", f"Memory at N={n_sim} (Bytes)": csr_bytes, "Savings (%)": round((1 - csr_bytes / dense_bytes) * 100, 2)},
        ]
    )
