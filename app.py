import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st

st.set_page_config(
    page_title="Portofolio Aljabar Matriks - Aliran Air",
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

NAMA_SIMPUL = [
    "S1 (Sumber Barat)",
    "S2 (Bak Utama)",
    "S3 (Reservoir Utara)",
    "S4 (Cabang Tengah)",
    "S5 (Sumur Timur)",
]

DAFTAR_PIPA = [
    ("x1", 0, 1, "S1 -> S2"),
    ("x2", 2, 3, "S3 -> S4"),
    ("x3", 3, 1, "S4 -> S2"),
    ("x4", 2, 1, "S3 -> S2"),
    ("x5", 4, 1, "S5 -> S2"),
]

B_KONSISTEN = np.array([40.0, -110.0, 50.0, -10.0, 30.0])
B_TIDAK_KONSISTEN = np.array([40.0, -100.0, 50.0, -10.0, 30.0])


def hitung_rref(mat):
    M = mat.astype(float).copy()
    baris, kolom = M.shape
    pivot_cols = []
    r = 0
    for c in range(kolom):
        if r >= baris:
            break
        piv = r + int(np.argmax(np.abs(M[r:, c])))
        if abs(M[piv, c]) <= 1e-10:
            continue
        M[[r, piv]] = M[[piv, r]]
        M[r] = M[r] / M[r, c]
        for i in range(baris):
            if i != r and abs(M[i, c]) > 1e-10:
                M[i] -= M[i, c] * M[r]
        pivot_cols.append(c)
        r += 1
    M[np.abs(M) < 1e-10] = 0.0
    return M, pivot_cols


def hitung_lu(mat):
    n = mat.shape[0]
    U = mat.astype(float).copy()
    L = np.eye(n)
    P = np.eye(n)
    catatan = []

    for k in range(n):
        if abs(U[k, k]) <= 1e-10:
            pengganti = None
            for i in range(k + 1, n):
                if abs(U[i, k]) > 1e-10:
                    pengganti = i
                    break
            if pengganti is not None:
                catatan.append(
                    f"Ada pivot nol di posisi ({k+1},{k+1}), baris {k+1} ditukar dengan baris {pengganti+1}."
                )
                U[[k, pengganti]] = U[[pengganti, k]]
                P[[k, pengganti]] = P[[pengganti, k]]
                if k > 0:
                    L[[k, pengganti], :k] = L[[pengganti, k], :k]
            else:
                catatan.append(
                    f"Pivot nol di U[{k+1},{k+1}] = 0 (matriks singular, det(A) = 0)."
                )
                continue

        for i in range(k + 1, n):
            pengali = U[i, k] / U[k, k]
            L[i, k] = pengali
            U[i, k:] -= pengali * U[k, k:]

    U[np.abs(U) < 1e-10] = 0.0
    return P, L, U, catatan


def batas_t(b_vec):
    return max(0.0, -b_vec[3]), b_vec[2]


def aliran_dari_t(b_vec, t):
    return np.array([b_vec[0], t, t + b_vec[3], b_vec[2] - t, b_vec[4]])


def format_matriks(M):
    return np.array2string(np.round(M, 4), precision=4, suppress_small=True)


def gambar_jaringan(x_vec, b_vec, judul):
    posisi = {
        0: (0.0, 2.2),
        1: (2.2, 1.0),
        2: (1.0, 2.3),
        3: (1.0, 0.2),
        4: (3.4, 2.2),
    }

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    for i, (nama, u, v, rute) in enumerate(DAFTAR_PIPA):
        debit = x_vec[i]
        x0, y0 = posisi[u]
        x1, y1 = posisi[v]
        warna = "#2a78d6" if debit >= 0 else "#d95926"
        tebal = max(1.8, min(5.5, abs(debit) / 10.0))

        ax.plot([x0, x1], [y0, y1], color=warna, linewidth=tebal, zorder=1)
        ax.annotate(
            "",
            xy=(x0 + 0.68 * (x1 - x0), y0 + 0.68 * (y1 - y0)),
            xytext=(x0 + 0.42 * (x1 - x0), y0 + 0.42 * (y1 - y0)),
            arrowprops=dict(arrowstyle="-|>", color=warna, lw=2.2, mutation_scale=16),
            zorder=2,
        )

        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        geser_y = 0.14 if i != 2 else -0.18
        geser_x = 0.16 if i == 1 else 0.0
        ax.text(
            mx + geser_x,
            my + geser_y,
            f"{nama} = {debit:.1f}",
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=warna, alpha=0.92),
            zorder=5,
        )

    for i in range(5):
        px, py = posisi[i]
        b = b_vec[i]
        warna_node = "#1baf7a" if b > 0 else "#d95926" if b < 0 else "#64748b"
        ax.scatter(px, py, s=850, color=warna_node, edgecolors="#0f172a", linewidths=2, zorder=3)
        ax.text(px, py, f"S{i+1}", ha="center", va="center", color="white", fontweight="bold", fontsize=11, zorder=4)
        dy = 0.36 if i in (0, 2, 4) else -0.38
        ket = f"+{b:.1f} L/s" if b > 0 else f"{b:.1f} L/s"
        ax.text(px, py + dy, f"{NAMA_SIMPUL[i]}\n({ket})", ha="center", va="center", fontsize=8.5, color="#1e293b")

    legenda = [
        mpatches.Patch(color="#1baf7a", label="Air Masuk (+b)"),
        mpatches.Patch(color="#d95926", label="Air Keluar (-b)"),
        mpatches.Patch(color="#2a78d6", label="Aliran Pipa Normal"),
    ]
    ax.legend(handles=legenda, loc="lower left", fontsize=8.5)
    ax.set_xlim(-0.7, 4.1)
    ax.set_ylim(-0.6, 3.0)
    ax.set_title(judul, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    return fig


st.title("💧 Dashboard SPL Arus Aliran Air (NumPy + Matplotlib + Streamlit)")
st.caption("Prodi S1 Kecerdasan Artifisial • Semester Gasal 2026/2027 • Topik 2: Jaringan Pipa Air 5×5")

with st.sidebar:
    st.header("Pengaturan Data")
    pilihan = st.radio(
        "Pilih vektor b:",
        [
            "Data Normal (Konsisten)",
            "Data Ada Selisih (Tidak Konsisten)",
            "Input Angka Sendiri",
        ],
    )

    if pilihan == "Data Normal (Konsisten)":
        b_aktif = B_KONSISTEN.copy()
    elif pilihan == "Data Ada Selisih (Tidak Konsisten)":
        b_aktif = B_TIDAK_KONSISTEN.copy()
    else:
        b1 = st.number_input("b1 (Simpul 1)", value=40.0, step=5.0)
        b2 = st.number_input("b2 (Simpul 2)", value=-110.0, step=5.0)
        b3 = st.number_input("b3 (Simpul 3)", value=50.0, step=5.0)
        b4 = st.number_input("b4 (Simpul 4)", value=-10.0, step=5.0)
        b5 = st.number_input("b5 (Simpul 5)", value=30.0, step=5.0)
        b_aktif = np.array([b1, b2, b3, b4, b5])

    st.divider()
    st.write(f"Jumlah total b = **{b_aktif.sum():.2f} L/s**")
    if abs(b_aktif.sum()) < 1e-8:
        st.success("Konsisten (air masuk = air keluar)")
    else:
        st.warning("Tidak konsisten (air masuk != air keluar)")

U_svd, s_svd, Vt_svd = np.linalg.svd(A)
A_pinv = np.linalg.pinv(A)
x_pinv = A_pinv @ b_aktif
rank_A = int(np.linalg.matrix_rank(A))
rank_Ab = int(np.linalg.matrix_rank(np.column_stack([A, b_aktif])))
konsisten = rank_A == rank_Ab

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Gambar Jaringan & SPL",
        "2. Tugas 1-3 (Kolom, Null, Norma Min)",
        "3. Tugas 4 (Kuadrat Terkecil & Residual)",
        "4. Tugas 5-6 (Eigen & Transformasi)",
        "5. Tugas 7 (LU, SVD, Sparse)",
    ]
)

with tab1:
    kol_kiri, kol_kanan = st.columns([1.25, 1.0])
    with kol_kiri:
        st.subheader("Visualisasi Aliran Air")
        if konsisten:
            t_min, t_max = batas_t(b_aktif)
            if t_min <= t_max:
                t_nilai = st.slider(
                    "Geser parameter t (debit pipa x2):",
                    min_value=float(t_min),
                    max_value=float(t_max),
                    value=float(np.clip(x_pinv[1], t_min, t_max)),
                    step=1.0,
                )
            else:
                st.warning("Tidak ada nilai t yang membuat semua pipa ≥ 0.")
                t_nilai = float(x_pinv[1])
            x_tampil = aliran_dari_t(b_aktif, t_nilai)
            fig_pipa = gambar_jaringan(x_tampil, b_aktif, f"Aliran Air Saat t = {t_nilai:.1f} L/dtk")
        else:
            x_tampil = x_pinv
            fig_pipa = gambar_jaringan(x_tampil, b_aktif, "Perkiraan Aliran (Kuadrat Terkecil)")
        st.pyplot(fig_pipa)
        plt.close(fig_pipa)

    with kol_kanan:
        st.subheader("Matriks A dan Vektor b")
        st.code(f"A =\n{format_matriks(A)}\n\nb = {b_aktif}")
        st.write(f"- **det(A)** = `{np.linalg.det(A):.4f}` (singular)")
        st.write(f"- **rank(A)** = `{rank_A}` | **rank([A | b])** = `{rank_Ab}`")
        st.write("- **Status SPL:** " + ("Konsisten" if konsisten else "Tidak Konsisten"))

        st.subheader("Debit Tiap Pipa")
        baris_tabel = []
        for i, (nama, u, v, rute) in enumerate(DAFTAR_PIPA):
            baris_tabel.append(
                {
                    "Pipa": nama,
                    "Rute": rute,
                    "Debit (L/s)": round(float(x_tampil[i]), 4),
                    "Status": "Normal (>=0)" if x_tampil[i] >= -1e-9 else "Terbalik (<0)",
                }
            )
        st.table(baris_tabel)

with tab2:
    st.subheader("Tugas 1: Kolom Bergantung Linier, Rank, dan Basis Ruang Kolom")
    R_rref, piv_cols = hitung_rref(A)
    c1, c2 = st.columns(2)
    with c1:
        st.write("Bentuk RREF matriks A:")
        st.code(format_matriks(R_rref))
    with c2:
        st.info(
            "- Kolom pivot: **a1, a2, a3, a5**\n"
            "- Relasi kolom: **a4 = a2 + a3** (jadi kolom bergantung linier)\n"
            f"- **rank(A) = {rank_A}**, **dimensi ruang kolom = {rank_A}**\n"
            "- Basis ruang kolom: **{a1, a2, a3, a5}**"
        )

    st.divider()
    st.subheader("Tugas 2: Syarat Konsistensi, Ruang Null, dan Batas Parameter t")
    st.write(
        "Semua baris matriks A kalau dijumlahkan hasilnya nol, jadi syarat konsistensi rank([A|b]) = rank(A) adalah "
        "**b1 + b2 + b3 + b4 + b5 = 0** (total air masuk = total air keluar)."
    )
    st.write(
        "Basis ruang null adalah **n = [0, 1, 1, -1, 0]ᵀ**, yang artinya air berputar di loop segitiga S2-S3-S4."
    )
    if konsisten:
        tmin, tmax = batas_t(b_aktif)
        st.success(
            f"Solusi umum: x = [{b_aktif[0]:.1f}, 0, {b_aktif[3]:.1f}, {b_aktif[2]:.1f}, {b_aktif[4]:.1f}]ᵀ + t·[0, 1, 1, -1, 0]ᵀ | "
            f"Rentang parameter masuk akal: **{tmin:.1f} <= t <= {tmax:.1f} L/dtk**"
        )

    st.divider()
    st.subheader("Tugas 3: Vektor Tegak Lurus Baris A & Solusi Norma Terkecil")
    n_vec = np.array([0.0, 1.0, 1.0, -1.0, 0.0])
    st.write("Hasil dot product semua baris A dengan vektor ruang null n = [0, 1, 1, -1, 0]ᵀ:")
    st.code(f"A @ n = {A @ n_vec}  (semua 0, artinya tegak lurus)")

    if konsisten:
        t_min_norm = (b_aktif[2] - b_aktif[3]) / 3.0
        tmin, tmax = batas_t(b_aktif)
        t_grid = np.linspace(min(tmin, t_min_norm) - 5, max(tmax, t_min_norm) + 5, 200)
        norm_vals = [np.linalg.norm(aliran_dari_t(b_aktif, t)) for t in t_grid]

        fig_norm, ax_norm = plt.subplots(figsize=(6.5, 3.5))
        ax_norm.plot(t_grid, norm_vals, color="#2a78d6", linewidth=2, label="||x(t)||")
        ax_norm.scatter([t_min_norm], [np.linalg.norm(x_pinv)], color="#d95926", s=70, zorder=5, label=f"Minimum (t={t_min_norm:.2f})")
        ax_norm.grid(True, linestyle="--", alpha=0.4)
        ax_norm.set_xlabel("Parameter t (L/dtk)")
        ax_norm.set_ylabel("Panjang vektor ||x(t)||")
        ax_norm.set_title("Grafik Panjang Vektor Solusi ||x(t)||", fontweight="bold")
        ax_norm.legend()
        plt.tight_layout()

        col_n1, col_n2 = st.columns([1.3, 1.0])
        col_n1.pyplot(fig_norm)
        plt.close(fig_norm)
        col_n2.write("Solusi norma terkecil:")
        col_n2.code(f"x_min = {np.round(x_pinv, 4)}\n||x_min|| = {np.linalg.norm(x_pinv):.4f}")

with tab3:
    st.subheader("Tugas 4: Data Tidak Konsisten, Kuadrat Terkecil & Residual")
    b_ls = B_TIDAK_KONSISTEN if konsisten else b_aktif
    x_ls = A_pinv @ b_ls
    Ax_ls = A @ x_ls
    residual = b_ls - Ax_ls

    col_ls1, col_ls2 = st.columns(2)
    with col_ls1:
        st.write("Data tidak konsisten b':")
        st.code(f"b' = {b_ls}\nJumlah b' = {b_ls.sum():.1f} (!= 0)")
        st.write("Solusi kuadrat terkecil:")
        st.code(f"x_hat = {np.round(x_ls, 4)}")
        st.metric("Panjang Residual ||r||", f"{np.linalg.norm(residual):.4f}")
    with col_ls2:
        st.write("Hasil perkiraan Ax̂ dan sisa (residual r = b' - Ax̂):")
        st.code(
            f"A @ x_hat = {np.round(Ax_ls, 4)}\n"
            f"residual  = {np.round(residual, 4)}\n"
            f"Cek A^T @ r = {np.round(A.T @ residual, 8)}"
        )

with tab4:
    st.subheader("Tugas 5: Nilai Eigen, Vektor Eigen & Diagonalisasi (A = P D P⁻¹)")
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
    galat = np.max(np.abs(P_eig @ D_eig @ P_inv - A))

    ce1, ce2, ce3 = st.columns(3)
    with ce1:
        st.write("Matriks P:")
        st.code(format_matriks(P_eig))
    with ce2:
        st.write("Matriks D:")
        st.code(format_matriks(D_eig))
    with ce3:
        st.write("Matriks P⁻¹:")
        st.code(format_matriks(P_inv))
    st.success(f"Cek P @ D @ P⁻¹ - A: selisih maksimal = {galat:.2e}")

    st.divider()
    st.subheader("Tugas 6: Transformasi Linier T(x) = Ax, Kernel, Range & Rank-Nullity")
    c_in = st.columns(5)
    x_uji = np.array(
        [
            c_in[0].number_input("x1", value=40.0, step=5.0, key="tx1"),
            c_in[1].number_input("x2", value=20.0, step=5.0, key="tx2"),
            c_in[2].number_input("x3", value=10.0, step=5.0, key="tx3"),
            c_in[3].number_input("x4", value=30.0, step=5.0, key="tx4"),
            c_in[4].number_input("x5", value=30.0, step=5.0, key="tx5"),
        ]
    )
    y_uji = A @ x_uji
    st.code(f"T(x) = A @ x = {np.round(y_uji, 4)}  (jumlah = {y_uji.sum():.4f})")
    st.info("Teorema Rank-Nullity: rank(T) + nullity(T) = 4 + 1 = 5.")

with tab5:
    st.subheader("Tugas 7: Dekomposisi LU dan Pivot Nol")
    P_lu, L_lu, U_lu, catatan = hitung_lu(A)
    for item in catatan:
        st.warning(item)
    cl1, cl2, cl3 = st.columns(3)
    with cl1:
        st.write("Matriks P:")
        st.code(format_matriks(P_lu))
    with cl2:
        st.write("Matriks L:")
        st.code(format_matriks(L_lu))
    with cl3:
        st.write("Matriks U:")
        st.code(format_matriks(U_lu))
    st.caption(f"Cek selisih max|P@A - L@U| = {np.max(np.abs(P_lu @ A - L_lu @ U_lu)):.2e}")

    st.divider()
    st.subheader("Nilai Singular (SVD) dan Pseudoinvers A⁺")
    st.write(f"Nilai singular: {np.round(s_svd, 4)}")
    cs1, cs2 = st.columns(2)
    with cs1:
        st.write("Matriks U:")
        st.code(format_matriks(U_svd))
    with cs2:
        st.write("Matriks Vᵀ:")
        st.code(format_matriks(Vt_svd))
    st.write("Matriks Pseudoinvers A⁺:")
    st.code(format_matriks(A_pinv))

    st.divider()
    st.subheader("Sparsitas Matriks & Ukuran Penyimpanan")
    nnz = int(np.count_nonzero(A))
    total_el = A.size
    n_sim = st.slider("Simulasi ukuran matriks N×N:", 5, 2000, 5, step=5)
    nnz_sim = 2 * n_sim
    dense_bytes = n_sim * n_sim * 8
    coo_bytes = nnz_sim * (4 + 4 + 8)
    csr_bytes = nnz_sim * 8 + nnz_sim * 4 + (n_sim + 1) * 4

    st.write(f"Matriks 5×5 punya **{nnz} angka bukan nol** dan **{total_el - nnz} angka nol** (sparsitas **{(1 - nnz/total_el)*100:.0f}%**).")
    st.table(
        [
            {"Format": "Biasa / Dense", f"Memori N={n_sim} (Byte)": dense_bytes, "Hemat (%)": 0.0},
            {"Format": "Sparse COO", f"Memori N={n_sim} (Byte)": coo_bytes, "Hemat (%)": round((1 - coo_bytes / dense_bytes) * 100, 2)},
            {"Format": "Sparse CSR", f"Memori N={n_sim} (Byte)": csr_bytes, "Hemat (%)": round((1 - csr_bytes / dense_bytes) * 100, 2)},
        ]
    )
