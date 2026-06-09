# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import os
import scipy.sparse as sp
from collections import defaultdict

# ======================= 你原有的函数（尽量保持） =======================

def load_data(PPIfile):
    import re
    relations = defaultdict(list)
    protein_id, id_protein = {}, {}
    bad_lines = 0
    bad_examples = []

    def split_smart(s):
        if '\t' in s: parts = s.split('\t')
        elif ',' in s: parts = s.split(',')
        elif ';' in s: parts = s.split(';')
        else: parts = re.split(r'\s+', s.strip())
        return [p.strip() for p in parts if p.strip()]

    header_keywords = {'protein1','protein2','protein_a','protein_b',
                       'source','target','gene1','gene2','interactora','interactorb'}

    with open(PPIfile, 'r', encoding='utf-8', errors='ignore') as f:
        for ln, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            parts = split_smart(line)
            if not parts: continue
            first = parts[0].lstrip('\ufeff')
            if any(tok.lower() in header_keywords for tok in parts[:2]):
                continue
            if len(parts) < 2:
                bad_lines += 1
                if len(bad_examples) < 5:
                    bad_examples.append((ln, raw.rstrip('\n')))
                continue
            a, b = first, parts[1]
            if a == b:
                continue
            if a not in protein_id:
                idx = len(protein_id); protein_id[a] = idx; id_protein[idx] = a
            if b not in protein_id:
                idx = len(protein_id); protein_id[b] = idx; id_protein[idx] = b
            u, v = protein_id[a], protein_id[b]
            if v not in relations[u]:
                relations[u].append(v)
                relations[v].append(u)

    if bad_lines:
        print(f"[warn] 跳过 {bad_lines} 行异常或表头；示例最多5条：", bad_examples[:5])
    return relations, protein_id, id_protein


def cal_cosine(x, y):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    den = (np.linalg.norm(x) * np.linalg.norm(y)) + 1e-12
    return float(np.dot(x, y) / den)


def construct_net_embedding(id_protein, protein_id, relations, w, emd_file):
    """返回: w, relations, emd（A3 需要 emd）"""
    emd = {}
    lengths = set()
    with open(emd_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip().split()
            if not parts: continue
            # 跳过非数值表头
            try:
                _ = [float(x) for x in parts[1:]]
            except ValueError:
                continue
            name = parts[0]
            vec = [float(v) for v in parts[1:]]
            if name in protein_id:
                emd[protein_id[name]] = vec
                lengths.add(len(vec))
    if len(lengths) > 1:
        print(f"[warn] 嵌入维度不一致: {lengths}")

    N = len(id_protein)
    for u in range(N):
        if u not in emd: continue
        for v in relations[u]:
            if v not in emd: continue
            w[u][v] = cal_cosine(emd[u], emd[v])
            w[v][u] = w[u][v]
    return w, relations, emd


def cal_density(nodes, w):
    if len(nodes) <= 1: return 0.0
    s = 0.0
    for u in nodes:
        for v in nodes:
            if u != v: s += w[u][v]
    return s / (len(nodes) * (len(nodes) - 1))


# —— 新版选核（与 score_fn 完全一致）
def select_cores_consistent(initial_cores, score_fn):
    Cores_score = [(set(core), float(score_fn(core))) for core in initial_cores]
    Cores_score.sort(key=lambda x: x[1], reverse=True)
    if not Cores_score:
        print("Cores_score is empty!"); return []
    Cores = []
    while True:
        new_cores = []
        cur_core = set(Cores_score[0][0])
        Cores.append(cur_core)
        for i,(core,_) in enumerate(Cores_score):
            if i == 0: continue
            if len(core & cur_core) == 0:
                new_cores.append(core)
            elif len(core - cur_core) >= 3:
                new_cores.append(core - cur_core)
        Cores_score = [(c, float(score_fn(c))) for c in new_cores]
        Cores_score.sort(key=lambda x: x[1], reverse=True)
        if len(Cores_score) == 1:
            Cores.append(set(Cores_score[0][0])); break
        if not Cores_score: break
    return Cores


def extension(Cores, id_protein, w, thres):
    complexes = []
    N = len(id_protein)
    for core in Cores:
        comp = set(core)
        for i in range(N):
            if i in core: continue
            conn = sum(w[i][j] for j in core) / max(1,len(core))
            if conn >= thres: comp.add(i)
        complexes.append(comp)
    return complexes


def save_result(complexes, id_protein, result_file):
    with open(result_file, 'w', encoding='utf-8') as f:
        rid = 0
        for comp in complexes:
            if len(comp) >= 3:
                rid += 1
                f.write(str(rid) + ' ' + ' '.join(id_protein[i] for i in comp) + '\n')
    print('Save results ->', result_file)


# ======================= 评测（保持原样） =======================

def _os_matrix(pcs, kcs):
    M = np.zeros((len(pcs), len(kcs)))
    for i,pc in enumerate(pcs):
        s1 = set(pc)
        for j,kc in enumerate(kcs):
            s2 = set(kc)
            inter = len(s1 & s2)
            M[i,j] = float(inter*inter)/(len(s1)*len(s2))
    return M

def _Npc(pcs, kcs, M, lam=0.1):
    n = 0
    for i in range(len(pcs)):
        if (M[i,:] >= lam).any(): n += 1
    return n

def _Nkc(pcs, kcs, M, lam=0.1):
    n = 0
    for j in range(len(kcs)):
        if (M[:,j] >= lam).any(): n += 1
    return n

def _acc(pcs, kcs):
    Sn_up = 0
    Sn_down = sum(len(k) for k in kcs)
    for kc in kcs:
        s2 = set(kc)
        Sn_up += max(len(set(pc)&s2) for pc in pcs) if pcs else 0
    Sn = float(Sn_up)/float(Sn_down) if Sn_down>0 else 0.0

    PPV_up = 0; PPV_down = 0
    for pc in pcs:
        s1 = set(pc); best = 0
        for kc in kcs:
            inter = len(s1 & set(kc))
            best = max(best, inter)
            PPV_down += inter
        PPV_up += best
    PPV = float(PPV_up)/float(PPV_down) if PPV_down>0 else 0.0
    return np.sqrt(Sn*PPV) if Sn>0 and PPV>0 else 0.0

def evaluate_results(pc_file, kc_file):
    pcs, kcs = [], []
    with open(pc_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip().split()
            if parts: pcs.append(parts[1:])
    with open(kc_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip().split()
            if parts: kcs.append(parts[1:])

    print('pc number: ', len(pcs))
    print('kc number: ', len(kcs))
    M = _os_matrix(pcs, kcs)
    Npc = _Npc(pcs, kcs, M); NkC = _Nkc(pcs, kcs, M)
    P = float(Npc)/len(pcs) if pcs else 0.0
    R = float(NkC)/len(kcs) if kcs else 0.0
    F = 2*P*R/(P+R) if (P+R)>0 else 0.0
    Acc = _acc(pcs, kcs)
    print("N_pc:", Npc, "N_kc:", NkC, "Recall:", R, "Precision:", P,
          "F-measure:", F, "Acc:", Acc, "F+ACC:", F+Acc)
    return len(pcs), len(kcs), Npc, NkC, R, P, F, Acc


# ======================= 超图工具：重排到本地索引 =======================

def _load_node_ids_tsv(tsv_path):
    df = pd.read_csv(tsv_path, sep="\t")
    if df.shape[1] == 0:
        raise RuntimeError(f"空的 node_ids 文件: {tsv_path}")
    return df.iloc[:, 0].astype(str).tolist()

def _load_H_from_hyperedges(hyperedges_txt, node_id_tsv, protein_id):
    """用 hyperedges_final.txt + NODE_ID_TSV 构造 H(N×E)，并重排到本地索引"""
    node_ids_train = _load_node_ids_tsv(node_id_tsv)
    pos_train = {nid:i for i,nid in enumerate(node_ids_train)}

    rows, cols = [], []
    with open(hyperedges_txt, "r", encoding="utf-8", errors="ignore") as f:
        for j, raw in enumerate(f):
            parts = raw.strip().split()
            if not parts: continue
            names = parts[2:] if (parts[0].lower()=="hyperedge" and len(parts)>=3) else parts
            idxs = [pos_train[n] for n in names if n in pos_train]
            for i in idxs: rows.append(i); cols.append(j)
    E = (max(cols)+1) if cols else 0
    H_train = sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                            shape=(len(node_ids_train), E)).tocsr()

    N_local = len(protein_id)
    name2local = protein_id
    train2local = np.full(len(node_ids_train), -1, dtype=np.int64)
    hit = 0
    for i, name in enumerate(node_ids_train):
        j = name2local.get(name, -1)
        train2local[i] = j
        if j >= 0: hit += 1

    r_train, c_train = H_train.nonzero()
    keep = train2local[r_train] >= 0
    r_new = train2local[r_train[keep]]
    c_new = c_train[keep]
    data = H_train.data[keep]
    H_local = sp.coo_matrix((data, (r_new, c_new)), shape=(N_local, E),
                            dtype=np.float32).tocsr()

    stats = dict(train_N=len(node_ids_train), local_N=N_local, matched=int(hit),
                 coverage_local=float(hit)/float(N_local) if N_local>0 else 0.0,
                 E=E, nnz=int(H_local.nnz))
    return H_local, stats

def _hyper_2section_row_norm(H, min_size=3, max_size=50, mode="idf"):
    """过滤 |e| 范围 + IDF 降权 + 行归一"""
    if H.shape[1] == 0:
        return sp.csr_matrix((H.shape[0], H.shape[0]), dtype=np.float32)
    H = H.tocsr(copy=True)
    deg_e = np.asarray(H.sum(axis=0)).ravel().astype(np.int32)
    keep = (deg_e >= min_size) & (deg_e <= max_size)
    if keep.sum() == 0:
        return sp.csr_matrix((H.shape[0], H.shape[0]), dtype=np.float32)
    H = H[:, keep]; deg_e = deg_e[keep].astype(np.float32)

    if mode == "idf":   w = 1.0 / np.log1p(deg_e)
    elif mode == "sqrt":w = 1.0 / np.sqrt(np.maximum(deg_e, 1.0))
    else:               w = 1.0 / np.maximum(deg_e, 1.0)

    De_inv = sp.diags(w)
    T = H @ De_inv @ H.T
    T.setdiag(0.0); T.eliminate_zeros()
    Dv = np.asarray(T.sum(axis=1)).ravel().astype(np.float32); Dv[Dv==0]=1.0
    A = sp.diags(1.0/Dv) @ T
    return A.tocsr()

def _fuse_dense_w_with_hyper(w_dense, A_hyper_csr, beta=0.65):
    if A_hyper_csr.nnz == 0:
        print("[info] A_hyper 为空，退回原余弦权重"); return w_dense
    A = A_hyper_csr.toarray().astype(np.float32)
    mW = float(w_dense[w_dense!=0].mean()) if np.any(w_dense!=0) else 1.0
    mA = float(A[A!=0].mean()) if np.any(A!=0) else 1.0
    scale = (mW/mA) if mA>0 else 1.0
    return beta*w_dense + (1.0-beta)*(A*scale)

def _fuse_dense_w_with_hyper_local(W, A, tau_w=0.2, tau_a=0.05):
    """按边自适应融合"""
    W = W.astype(np.float32, copy=True)
    A = A.astype(np.float32, copy=False)
    mW = float(W[W != 0].mean()) if np.any(W != 0) else 1.0
    mA = float(A[A != 0].mean()) if np.any(A != 0) else 1.0
    if mA > 0: A *= (mW/mA)
    sw = (W >= tau_w).astype(np.float32)
    sa = (A >= tau_a).astype(np.float32)
    Beta = 0.5 * np.ones_like(W, dtype=np.float32)
    Beta = np.where((sw == 1) & (sa == 0), 1.0, Beta)
    Beta = np.where((sw == 0) & (sa == 1), 0.0, Beta)
    return Beta * W + (1.0 - Beta) * A


# ============ 先用融合后的 w“净化”成 PPI（可选） ============
def _dump_ppi_from_w(id_protein, w, out_path, thr=0.08, topk=60, mutual=True):
    N = len(id_protein)
    names = [id_protein[i] for i in range(N)]
    order = np.argsort(-w, axis=1)
    topk_mask = np.zeros_like(w, dtype=bool)
    for i in range(N):
        idx = order[i, :min(topk, N-1)]
        topk_mask[i, idx] = True
    with open(out_path, "w", encoding="utf-8") as f:
        for i in range(N):
            for j in range(i+1, N):
                ok = (w[i,j] >= thr)
                if mutual: ok = ok and topk_mask[i,j] and topk_mask[j,i]
                if ok: f.write(f"{names[i]}\t{names[j]}\n")


# ---------- A2：超边一致性 ----------
def _hyper_cohesion_score(core, H):
    if H.shape[1] == 0 or len(core) < 2: return 0.0
    idx = np.fromiter(core, dtype=np.int64)
    Hsub = H[idx, :]
    ratio = Hsub.sum(axis=0).A.ravel() / float(len(core))
    return float(ratio.mean())


# ---------- A3：意图（新版：节点空间） ----------
def _load_edge_embeddings(edge_emb_file):
    if edge_emb_file is None or not os.path.isfile(edge_emb_file): return None
    ext = os.path.splitext(edge_emb_file)[1].lower()
    if ext == ".npy": return np.load(edge_emb_file).astype(np.float32)
    vecs = []
    with open(edge_emb_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.strip().split()
            if not p: continue
            try:
                vals = [float(x) for x in p]
            except ValueError:
                try: vals = [float(x) for x in p[1:]]
                except ValueError: continue
            vecs.append(vals)
    return np.asarray(vecs, dtype=np.float32) if vecs else None

def _intent_vector_for_core_nodes(H, core, emd, topk):
    """
    用“节点空间”的意图向量（与 z_i 同空间）：
      1) 统计核心对每条超边的命中次数，取 topk；
      2) 收集这些超边覆盖到的节点集合 U；
      3) intent = mean(emd[u] for u in U)；若 U 为空，退回 mean(core)。
    返回 (intent_vec, support)
    """
    core = list(core)
    has_core_vecs = [np.asarray(emd[j], dtype=np.float32) for j in core if j in emd]
    if len(has_core_vecs) == 0:
        return None, 0
    fallback = np.mean(has_core_vecs, axis=0)

    if H.shape[1] == 0:
        v = fallback
        n = np.linalg.norm(v) + 1e-9
        return v / n, 0

    idx = np.fromiter(core, dtype=np.int64)
    hits = H[idx, :].sum(axis=0).A.ravel()
    order = np.argsort(-hits)[:max(1, int(topk))]
    support = int(hits[order].sum())

    rows = set()
    for e in order:
        r = H[:, e].nonzero()[0]
        rows.update(r.tolist())
    rows = [r for r in rows if r in emd]

    if len(rows) == 0:
        v = fallback
    else:
        v = np.mean([np.asarray(emd[r], dtype=np.float32) for r in rows], axis=0)

    n = np.linalg.norm(v) + 1e-9
    return v / n, support


# ======================= A4：亚细胞定位 =======================

def _canonical_loc(tok:str)->str:
    t = tok.strip().lower()
    if not t: return ""
    if "nucleus" in t or "nucleol" in t: return "nucleus"
    if "mitochond" in t: return "mitochondrion"
    if "cytoplas" in t: return "cytoplasm"
    if "vacuole" in t or "lumen" in t: return "vacuole"
    if "golgi" in t: return "golgi"
    if "peroxi" in t: return "peroxisome"
    if "endoplasmic" in t or t=="er": return "er"
    if "endosome" in t: return "endosome"
    if "lysosome" in t: return "lysosome"
    if "secreted" in t or "extracellular" in t: return "secreted"
    if "cell" in t and "wall" in t: return "cell_wall"
    if "membrane" in t: return "membrane"
    return t

def _load_localization(scl_file, protein_id):
    loc_map = {}
    vocab = set()
    with open(scl_file, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            raw = raw.strip()
            if not raw: continue
            parts = raw.split()
            pid = parts[0]
            if pid not in protein_id:
                continue
            rest = raw[len(pid):].strip()
            toks = [x.strip() for x in rest.replace('\t',' ').split(',')]
            toks = [t for t in map(_canonical_loc, toks) if t]
            if not toks:
                continue
            idx = protein_id[pid]
            loc_set = set(toks)
            loc_map[idx] = loc_set
            vocab.update(loc_set)
    loc_vocab = sorted(vocab)
    print(f"[scl] loaded localization: nodes={len(loc_map)} unique_locs={len(loc_vocab)}")
    return loc_map, loc_vocab

def _build_A_loc(loc_map, loc_vocab, N):
    if len(loc_vocab)==0:
        return sp.csr_matrix((N,N), dtype=np.float32)
    col_index = {t:i for i,t in enumerate(loc_vocab)}
    rows, cols = [], []
    for u, s in loc_map.items():
        for t in s:
            rows.append(u); cols.append(col_index[t])
    data = np.ones(len(rows), dtype=np.float32)
    L = sp.coo_matrix((data, (rows, cols)), shape=(N, len(loc_vocab))).tocsr()
    S = L @ L.T
    S.setdiag(0.0); S.eliminate_zeros()
    dv = np.asarray(S.sum(axis=1)).ravel().astype(np.float32)
    dv[dv==0] = 1.0
    A_loc = sp.diags(1.0/dv) @ S
    print(f"[scl] A_loc nnz={A_loc.nnz}")
    return A_loc.tocsr()

def _loc_consistency(core, loc_map):
    if len(core)==0: return 0.0
    cnt = defaultdict(int)
    valid = 0
    for u in core:
        if u in loc_map:
            valid += 1
            for t in loc_map[u]:
                cnt[t] += 1
    if valid==0: return 0.0
    return max(cnt.values())/float(valid)


# ======================= A5：序列 CSV 通道 =======================

def _clean_id(s: str) -> str:
    if s is None: return ""
    s = str(s)
    s = s.replace('\ufeff', '').replace('"', '').replace("'", '')
    s = s.strip().upper()
    # 去常见数据库前缀 SP|YFL026W|..., TR|..., 取中间位点名
    if '|' in s and len(s.split('|')[0]) <= 3:
        parts = s.split('|')
        if len(parts) >= 2 and parts[1]:
            s = parts[1]
    return s

def _load_sequence_csv(seq_csv, protein_id, expect_first_col_name="ID"):
    df = pd.read_csv(seq_csv, encoding='utf-8', engine='python')
    if df.shape[1] < 2:
        raise RuntimeError(f"[seq] CSV 列数不足: {seq_csv}")

    id_col = df.columns[0]
    if expect_first_col_name and str(id_col).upper() != str(expect_first_col_name).upper():
        print(f"[seq] 注意：CSV 第一列名是 {id_col}，不是期望的 {expect_first_col_name}")

    ids_raw = df.iloc[:, 0].astype(str).map(_clean_id)
    X = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').astype('float32')
    good = ~X.isna().all(axis=1)
    ids_raw = ids_raw[good].reset_index(drop=True)
    X = X[good].fillna(0.0).to_numpy(dtype='float32')

    seq_map = {}
    miss_examples, hit = [], 0
    for i, name in enumerate(ids_raw):
        j = protein_id.get(name, -1)
        if j >= 0:
            seq_map[j] = X[i]
            hit += 1
        elif len(miss_examples) < 5:
            miss_examples.append(name)

    dim = X.shape[1]
    print(f"[seq] loaded sequence embeddings: {hit} matched nodes")
    if miss_examples:
        print(f"[seq] examples of unmatched IDs (≤5): {miss_examples}")
    stats = dict(total=int(len(ids_raw)), dim=int(dim), matched=int(hit))
    return seq_map, dim, stats

def _build_A_seq_from_map(seq_map, N, topk=50):
    """
    根据 seq_map（局部索引->向量）构造稀疏序列相似度图（Top-k 余弦），再做行归一。
    """
    if len(seq_map) == 0:
        return sp.csr_matrix((N, N), dtype=np.float32)
    # 固定顺序索引
    rows = sorted(seq_map.keys())
    idx_pos = {u:i for i,u in enumerate(rows)}
    U = np.stack([seq_map[u] for u in rows]).astype(np.float32)  # m x d
    # 归一化
    n = np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
    U = U / n
    # 相似度（稠密 m x m），对 m~3.6k 尺度可接受；随后做 Top-k 稀疏化
    S = U @ U.T
    np.fill_diagonal(S, 0.0)
    m = S.shape[0]
    k = min(max(1, int(topk)), m-1)
    # Top-k
    ind = np.argpartition(-S, kth=k, axis=1)[:, :k]
    data, rr, cc = [], [], []
    for i in range(m):
        js = ind[i]
        vals = S[i, js]
        # 过滤非正相似
        mask = vals > 0.0
        js = js[mask]; vals = vals[mask]
        rr.extend([rows[i]] * len(js))
        cc.extend([rows[j] for j in js])
        data.extend(vals.tolist())
    A = sp.coo_matrix((data, (rr, cc)), shape=(N, N), dtype=np.float32).tocsr()
    # 行归一
    dv = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)
    dv[dv==0] = 1.0
    A = sp.diags(1.0/dv) @ A
    return A.tocsr()

def _seq_consistency(core, seq_map):
    """核内序列一致性：取核内序列向量的平均，两两余弦的平均（无序列者跳过）"""
    vecs = [np.asarray(seq_map[u], dtype=np.float32) for u in core if u in seq_map]
    if len(vecs) < 2: return 0.0
    V = np.stack(vecs)
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    S = V @ V.T
    m = S.shape[0]
    return float((S.sum() - np.trace(S)) / float(m*(m-1)))

def _seq_core_prototype(core, seq_map):
    """核心的序列原型（平均向量单位化），若不可得返回 None"""
    vecs = [np.asarray(seq_map[u], dtype=np.float32) for u in core if u in seq_map]
    if len(vecs) == 0: return None
    v = np.mean(vecs, axis=0)
    n = np.linalg.norm(v) + 1e-9
    return v / n


# ======================= 主流程 =======================

def msbio_pci(PPI_file, emd_file, extension_thres, result_file, ref,
           # A1（超图）
           hyperedges_txt=None, node_id_tsv=None, beta=0.65,
           adaptive_fuse=False, tau_w=0.2, tau_a=0.05,
           filter_before_cliques=False, filt_thr=0.08, filt_topk=60, filt_mutual=True,
           # A2
           use_a2=False, alpha=1.0, a2_min_coh=0.0,
           # A3
           use_a3=False, gamma=0.0, intent_topk=50, edge_emb_file=None,
           a3_eta_intent=0.0, a3_sup_thr=0.0, a3_sup_ratio=0.0,
           # ===== A4（SCL） =====
           scl_file=None,
           use_a4_fuse=False, use_a4_core=False, use_a4_expand=False,
           # ===== A5（SEQ CSV）=====
           seq_file=None,
           use_seq_fuse=False, use_seq_core=False, use_seq_expand=False,
           # 融合权重
           beta_cos=0.85, beta_hyp=0.10, beta_loc=0.05, beta_seq=0.00,
           a2_w_density=0.7, a2_w_cohesion=0.2, a2_w_loc=0.1, a2_w_seq=0.0,
           # A4 & A5 扩展策略
           loc_mode="soft", loc_bonus=0.08,
           seq_eta=0.20, seq_bonus=0.06):
    """
    A1: w 与超图 2-section/定位/序列 融合
    A2: 核排序（密度 + 超边一致性 + 定位一致性 + 序列一致性）
    A3: 扩展（意图门控/加成 + 定位软/硬 + 序列软加成）
    """

    # === 1) PPI + 余弦 ===
    relations, protein_id, id_protein = load_data(PPI_file)
    N = len(protein_id)
    w = np.zeros((N, N), dtype=np.float32)
    w, relations, emd = construct_net_embedding(id_protein, protein_id, relations, w, emd_file)

    # === A4：加载定位 & A_loc ===
    if scl_file and os.path.isfile(scl_file):
        loc_map, loc_vocab = _load_localization(scl_file, protein_id)
        A_loc = _build_A_loc(loc_map, loc_vocab, N) if use_a4_fuse else sp.csr_matrix((N,N), dtype=np.float32)
    else:
        loc_map, loc_vocab = {}, []
        A_loc = sp.csr_matrix((N,N), dtype=np.float32)
        if scl_file: print(f"[scl] file not found -> {scl_file}")

    # === A5：加载序列 CSV & A_seq ===
    seq_map = {}
    if seq_file and os.path.isfile(seq_file):
        seq_map, seq_dim, seq_stats = _load_sequence_csv(seq_file, protein_id, expect_first_col_name="ID")
        if seq_stats['matched'] == 0:
            # 自动关掉序列通道，避免无效计算
            use_seq_fuse = use_seq_core = use_seq_expand = False
            print("[seq] no matched IDs -> disable seq channels")
        A_seq = _build_A_seq_from_map(seq_map, N, topk=50) if use_seq_fuse else sp.csr_matrix((N,N), dtype=np.float32)
    else:
        A_seq = sp.csr_matrix((N,N), dtype=np.float32)
        if seq_file: print(f"[seq] file not found -> {seq_file}")
        use_seq_fuse = use_seq_core = use_seq_expand = False

    # === 2) A1: 融合 ===
    if hyperedges_txt and node_id_tsv and os.path.isfile(hyperedges_txt) and os.path.isfile(node_id_tsv):
        H, stats = _load_H_from_hyperedges(hyperedges_txt, node_id_tsv, protein_id)
        print(f"[align] H(train)->local: matched {stats['matched']}/{stats['local_N']} "
              f"({stats['coverage_local']:.3f}), E={stats['E']}, nnz={stats['nnz']}")
        A_hyper = _hyper_2section_row_norm(H)
        print(f"[info] A_hyper nnz={A_hyper.nnz}")

        if adaptive_fuse:
            print(f"[info] A1: 使用按边自适应融合 (tau_w={tau_w}, tau_a={tau_a})")
            w = _fuse_dense_w_with_hyper_local(w, A_hyper.toarray(), tau_w=tau_w, tau_a=tau_a)
            if use_a4_fuse and A_loc.nnz>0:
                w = 0.95*w + 0.05*A_loc.toarray()
            if use_seq_fuse and A_seq.nnz>0:
                w = 0.95*w + 0.05*A_seq.toarray()
        else:
            # 线性多路融合（对齐尺度）
            Wc = w
            Wh = A_hyper.toarray().astype(np.float32)
            Wl = A_loc.toarray().astype(np.float32) if use_a4_fuse and A_loc.nnz>0 else np.zeros_like(Wc)
            Ws = A_seq.toarray().astype(np.float32) if use_seq_fuse and A_seq.nnz>0 else np.zeros_like(Wc)

            def _scale(mat, ref):
                mr = float(ref[ref!=0].mean()) if np.any(ref!=0) else 1.0
                mm = float(mat[mat!=0].mean())  if np.any(mat!=0)  else 1.0
                return mat * (mr/mm) if mm>0 else mat

            Wh = _scale(Wh, Wc)
            if np.any(Wl!=0): Wl = _scale(Wl, Wc)
            if np.any(Ws!=0): Ws = _scale(Ws, Wc)

            s = beta_cos + beta_hyp + (beta_loc if np.any(Wl!=0) else 0.0) + (beta_seq if np.any(Ws!=0) else 0.0)
            beta_cos_ = beta_cos/s
            beta_hyp_ = beta_hyp/s
            beta_loc_ = (beta_loc/s) if np.any(Wl!=0) else 0.0
            beta_seq_ = (beta_seq/s) if np.any(Ws!=0) else 0.0

            w = beta_cos_*Wc + beta_hyp_*Wh + beta_loc_*Wl + beta_seq_*Ws
            print(f"[info] A1: 融合通道/权重 = cos:{beta_cos_:.2f}, hyp:{beta_hyp_:.2f}"
                  f"{', loc:'+format(beta_loc_, '.2f') if beta_loc_>0 else ''}"
                  f"{', seq:'+format(beta_seq_, '.2f') if beta_seq_>0 else ''}")

        _ = _load_edge_embeddings(edge_emb_file) if (use_a3 and gamma>0.0) else None
    else:
        print("[warn] 未提供有效 hyperedges/node_ids，跳过 A1")
        H = sp.csr_matrix((N,0), dtype=np.float32)
        # 只把定位/序列并到 cos 上（若要求）
        Wc = w
        add = Wc.copy()
        s = beta_cos
        if use_a4_fuse and A_loc.nnz>0:
            Wl = A_loc.toarray().astype(np.float32)
            ml = float(Wl[Wl!=0].mean()) if np.any(Wl!=0) else 1.0
            mr = float(Wc[Wc!=0].mean()) if np.any(Wc!=0) else 1.0
            Wl = Wl*(mr/ml) if ml>0 else Wl
            add = add + (beta_loc*Wl); s += beta_loc
        if use_seq_fuse and A_seq.nnz>0:
            Ws = A_seq.toarray().astype(np.float32)
            ms = float(Ws[Ws!=0].mean()) if np.any(Ws!=0) else 1.0
            mr = float(Wc[Wc!=0].mean()) if np.any(Wc!=0) else 1.0
            Ws = Ws*(mr/ms) if ms>0 else Ws
            add = add + (beta_seq*Ws); s += beta_seq
        w = add / max(s, 1e-9)

    # === 3) 用融合 w 先“净化”成 PPI，再交给 EXE 找团（可选） ===
    protein_out_file = 'E:/yangxiancan/identify/temp_result/BIOGRID_list.txt'
    with open(protein_out_file, 'w', encoding='utf-8') as f:
        for name in protein_id.keys(): f.write(name + '\n')

    ppi_num_file    = 'E:/yangxiancan/identify/temp_result/BIOGRID_num_file.txt'
    ppi_matrix_file = 'E:/yangxiancan/identify/temp_result/BIOGRID_matrix.txt'
    cliques_file    = 'E:/yangxiancan/identify/temp_result/BIOGRID_cliques.txt'

    ppi_for_exe = PPI_file
    if filter_before_cliques:
        ppi_filtered = 'E:/yangxiancan/identify/temp_result/ppi_filtered_by_w.txt'
        _dump_ppi_from_w(id_protein, w, ppi_filtered, thr=filt_thr, topk=filt_topk, mutual=filt_mutual)
        ppi_for_exe = ppi_filtered
        print(f"[info] 用过滤后的 PPI 找团: thr={filt_thr}, topk={filt_topk}, mutual={filt_mutual}")

    os.system("E:/yangxiancan/ConvertPPI.exe " + ppi_for_exe + " " + protein_out_file + " " + ppi_num_file + " " + ppi_matrix_file)
    os.system("E:/yangxiancan/Mining_Cliques.exe " + ppi_matrix_file + " 1 3 " + str(N) + " " + cliques_file)

    Cores = []
    with open(cliques_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip().split()
            if not parts: continue
            core = set(int(pid) for pid in parts[1:])
            if len(core) >= 3: Cores.append(list(core))

    # === 4) 选核（A2：密度/超边一致性/定位一致性/序列一致性） ===
    def _density(core):  return cal_density(core, w)
    def _cohesion(core): return _hyper_cohesion_score(core, H)
    def _loc(core):      return _loc_consistency(core, loc_map)
    def _seq(core):      return _seq_consistency(core, seq_map)

    if use_a2 and alpha < 1.0:
        # 三元/四元混合
        if use_a4_core or use_seq_core:
            s = a2_w_density + a2_w_cohesion + (a2_w_loc if use_a4_core else 0.0) + (a2_w_seq if use_seq_core else 0.0)
            wd = a2_w_density/s
            wc = a2_w_cohesion/s
            wl = (a2_w_loc/s) if use_a4_core else 0.0
            ws = (a2_w_seq/s) if use_seq_core else 0.0
            def score_fn(core):
                val = wd*_density(core) + wc*_cohesion(core)
                if use_a4_core: val += wl*_loc(core)
                if use_seq_core: val += ws*_seq(core)
                return val
        else:
            def score_fn(core):
                return alpha*_density(core) + (1.0-alpha)*_cohesion(core)
    else:
        def score_fn(core): return _density(core)

    Cores_score = [(set(core), float(score_fn(core))) for core in Cores]
    Cores_score.sort(key=lambda x: x[1], reverse=True)

    if use_a2 and a2_min_coh > 0.0:
        kept = []
        for core, sc in Cores_score:
            if _cohesion(core) >= a2_min_coh:
                kept.append(list(core))
        Cores = kept if kept else [list(c) for c,_ in Cores_score[:50]]
    else:
        Cores = [list(c) for c,_ in Cores_score]

    Cores = select_cores_consistent(Cores, score_fn)

    # === 5) 扩展（A3 可选 + A4 定位软/硬约束 + A5 序列软加成） ===
    if use_a3 and gamma > 0.0:
        intents, supports = [], []
        for core in Cores:
            iv, sup = _intent_vector_for_core_nodes(H, core, emd, intent_topk)
            intents.append(iv); supports.append(sup)

        def _extend_with_intent(core, intent_vec, support):
            S = set(core); comp = set(core)

            # A4: core 的主定位
            dom_loc = None
            if (use_a4_expand and len(S)>0):
                cnt = defaultdict(int)
                for u in S:
                    if u in loc_map:
                        for t in loc_map[u]: cnt[t]+=1
                if cnt: dom_loc = max(cnt, key=cnt.get)

            # A5: 核心序列原型
            seq_proto = _seq_core_prototype(S, seq_map) if use_seq_expand else None

            for i in range(N):
                if i in S: continue

                # A4：硬约束
                if use_a4_expand and loc_mode=="hard" and dom_loc is not None:
                    if i not in loc_map or dom_loc not in loc_map[i]:
                        continue

                conn = sum(w[i][j] for j in S) / max(1,len(S))

                # A4：软加成
                if use_a4_expand and loc_mode=="soft" and dom_loc is not None and i in loc_map:
                    if dom_loc in loc_map[i]:
                        conn = conn * (1.0 + float(loc_bonus))

                # —— A3：门控 + 乘法微调 —— #
                if intent_vec is not None and i in emd:
                    pass_gate = True
                    if use_a4_expand and dom_loc is not None:
                        pass_gate = (i in loc_map) and (dom_loc in loc_map[i])

                    if pass_gate and a3_sup_thr>0.0 and a3_sup_ratio>0.0:
                        strong = sum(1 for j in S if w[i][j] >= a3_sup_thr)
                        if strong / float(max(1,len(S))) < a3_sup_ratio:
                            pass_gate = False

                    if pass_gate and support < 1:
                        pass_gate = False

                    if pass_gate:
                        z = np.asarray(emd[i], dtype=np.float32)
                        cos = float(np.dot(z, intent_vec) / ((np.linalg.norm(z)*np.linalg.norm(intent_vec))+1e-9))
                        if cos >= a3_eta_intent:
                            conn = conn * (1.0 + gamma * min(max(cos, 0.0), 1.0))

                # A5：序列软加成
                if use_seq_expand and seq_proto is not None and (i in seq_map):
                    sv = seq_map[i].astype(np.float32)
                    sv = sv / (np.linalg.norm(sv) + 1e-9)
                    cos_s = float(np.dot(sv, seq_proto))
                    if cos_s >= seq_eta:
                        conn = conn * (1.0 + float(seq_bonus))

                if conn >= extension_thres: comp.add(i)
            return comp

        complexes = [_extend_with_intent(core, iv, sup) for core,iv,sup in zip(Cores, intents, supports)]
    else:
        # 只使用 A4/A5 的扩展定位/序列约束（若要求）
        if use_a4_expand or use_seq_expand:
            def _extend_loc_seq(core):
                S = set(core); comp = set(core)
                dom_loc = None
                if use_a4_expand:
                    cnt = defaultdict(int)
                    for u in S:
                        if u in loc_map:
                            for t in loc_map[u]: cnt[t]+=1
                    if cnt: dom_loc = max(cnt, key=cnt.get)

                seq_proto = _seq_core_prototype(S, seq_map) if use_seq_expand else None

                for i in range(N):
                    if i in S: continue
                    if use_a4_expand and loc_mode=="hard" and dom_loc is not None:
                        if i not in loc_map or dom_loc not in loc_map[i]:
                            continue
                    conn = sum(w[i][j] for j in S) / max(1,len(S))
                    if use_a4_expand and loc_mode=="soft" and dom_loc is not None and i in loc_map and dom_loc in loc_map[i]:
                        conn = conn * (1.0 + float(loc_bonus))
                    if use_seq_expand and seq_proto is not None and (i in seq_map):
                        sv = seq_map[i].astype(np.float32)
                        sv = sv / (np.linalg.norm(sv) + 1e-9)
                        cos_s = float(np.dot(sv, seq_proto))
                        if cos_s >= seq_eta:
                            conn = conn * (1.0 + float(seq_bonus))
                    if conn >= extension_thres: comp.add(i)
                return comp
            complexes = [_extend_loc_seq(core) for core in Cores]
        else:
            complexes = extension(Cores, id_protein, w, extension_thres)

    # === 6) 保存 + 评测 ===
    save_result(complexes, id_protein, result_file)
    if ref and os.path.isfile(ref):
        evaluate_results(result_file, ref)
