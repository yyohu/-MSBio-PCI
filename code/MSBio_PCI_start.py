# -*- coding: utf-8 -*-
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
import os, sys, importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

# 稳健导入
try:
    from MSBio_PCI import msbio_pci
except Exception:
    mod_path = HERE / "MSBio-PCI.py"
    spec = importlib.util.spec_from_file_location("MSBio-PCI", str(mod_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore
    DPCMNE = mod.DPCMNE


def parse_args(argv=None):
    """
    方案B：允许在代码中通过 parse_args([...]) 传入参数列表，模拟命令行。
    不传 argv（或传 None）时，行为与原 argparse 一致，读取 sys.argv。
    例如：
        from DPCMNEe_start import parse_args, main
        args = parse_args(['--sweep'])   # 等价于命令行传 --sweep
        main(args)
    """
    p = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter,
                       conflict_handler='resolve')

    # 原有
    p.add_argument('--input',
                   default='E:/yangxiancan/identify/BIOGRID_2025.txt',
                   help='input PPI file')
    p.add_argument('--output',
                   default='E:/yangxiancan/yeast/result_tau_w-tau_a/result_complexes.txt',
                   help='output complexes file')
    p.add_argument('--emd',
                   default='E:/yangxiancan/yeast/z_v_euclid_chaifen9.16.txt',
                   help='node embedding file')
    p.add_argument('--ref',
                   default='E:/yangxiancan/identify/CYC2008_3_236.txt',
                   help='reference file')
    p.add_argument('--thres', default=0.40, type=float,
                   help='扩展阈值（平均连通度）')

    # 超图文件（A1）
    p.add_argument('--hyperedges',
                   default='E:/yangxiancan/identify/hyperedges_final.txt',
                   help='hyperedges_final.txt')
    p.add_argument('--node_ids',
                   default='E:/yangxiancan/identify/node_index.tsv',
                   help='NODE_ID_TSV used in training')

    # A1（全局线性融合备用；若开启自适应融合则此项忽略）
    p.add_argument('--beta', type=float, default=0.90,
                   help='A1: 全局线性融合权重（余弦 vs 2-section）')

    # A2 / A3 参数（是否启用由代码开关决定；这里是超参）
    p.add_argument('--alpha', type=float, default=0.80,
                   help='A2: 密度/一致性混合系数（<1 才会启用一致性）')
    p.add_argument('--gamma', type=float, default=0.00,
                   help='A3: 意图加分权重（>0 才生效）')
    p.add_argument('--intent_topk', type=int, default=10,
                   help='A3: 取前多少条超边做意图平均')
    p.add_argument('--edge_emb', default='E:/yangxiancan/identify/z_e_euclid.npy',
                   help='A3: z_e_euclid.npy 或 .txt')

    # A4：亚细胞定位文件（protein \t loc1,loc2,...）
    p.add_argument('--scl',
                   default='E:/yangxiancan/identify/BIOGRID_2025_sbcell.txt',
                   help='subcellular localization file')

    # 序列 CSV（第一列为 ID，其余为数值特征）
    p.add_argument('--seq',
                   default='E:/yangxiancan/identify/ct_343dims_frequency.csv',
                   help='sequence feature CSV (first column ID, others numeric)')

    # 是否进行 tau_w / tau_a **完整网格**遍历
    p.add_argument('--sweep', action='store_true',
                   help='启用对 tau_w / tau_a 的完整网格遍历（0.1:0.1:1.0，共100组）')

    return p.parse_args(argv)


def _ensure_dir_for(path_str: str):
    """确保输出目录存在。"""
    try:
        out_path = Path(path_str)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"[WARN] 创建输出目录失败: {e} ({path_str})")


def _frange_01_step():
    """生成 0.1, 0.2, ..., 1.0 的 10 个值，避免浮点误差。"""
    for k in range(1, 11):
        yield round(k * 0.1, 1)


def run_single(args,
               adaptive_fuse=True,
               tau_w=0.20,
               tau_a=0.05,
               result_file=None):
    """封装单次运行，保持其余条件不变。"""
    _ensure_dir_for(result_file or args.output)

    print("[INFO] working_dir =", os.getcwd())
    print("[INFO] script_dir   =", str(HERE))
    print("[INFO] hyperedges   =", args.hyperedges)
    print("[INFO] node_ids     =", args.node_ids)
    print("[INFO] emd          =", args.emd)
    print("[INFO] scl          =", args.scl)
    print("[INFO] seq          =", args.seq)
    print("[INFO] output       =", result_file or args.output)

    # ========= 这里是所有“代码内开关”和阈值（保持原默认） =========
    # A1：融合方式：False=全局 beta；True=按边自适应融合
    adaptive_fuse_flag = adaptive_fuse
    tau_w_local, tau_a_local = tau_w, tau_a     # 自适应融合阈值

    # 先用融合后的 w 过滤 PPI 再找团（可开可关）
    filter_before_cliques = False
    filt_thr, filt_topk, filt_mutual = 0.08, 60, True

    # A2：核排序是否引入超边一致性（alpha<1 才真正生效）
    use_a2 = True
    a2_min_coh = 0.00             # 一致性硬阈值（0 表示不硬过滤）

    # A3：扩展阶段是否用“意图加分”
    use_a3 = True
    # —— 新版 A3 的门槛（已接入主流程）——
    a3_eta_intent = 0.15          # 意图余弦必须 ≥ 该值才加成（建议 0.05~0.2 之间微调）
    a3_sup_thr    = 0.10          # 与核心成员的“强连接”阈值（w>=thr 计为强连）
    a3_sup_ratio  = 0.10          # 至少多少比例的核心是强连（0.0 表示不开门槛）

    # A4：亚细胞定位（可分别在 A1/A2/A3 中启用）
    use_a4_fuse   = True   # 在 A1 融合中加入定位矩阵 A_loc
    use_a4_core   = True   # 在 A2 的核打分中加入定位一致性
    use_a4_expand = True   # 在扩展中做定位软/硬约束

    # A5：序列（CSV）三处使用
    use_seq_fuse   = True  # 在 A1 融合中加入序列相似度图 A_seq（Top-k 稀疏）
    use_seq_core   = True  # 在 A2 的核打分中加入序列一致性
    use_seq_expand = True  # 在 A3/扩展中做序列软加成/门控

    # A1 四路融合权重（仅 adaptive_fuse=False 时生效），四者相加≈1
    beta_cos, beta_hyp, beta_loc, beta_seq = 0.78, 0.12, 0.05, 0.05

    # A2 中各项权重（四者相加=1.0）
    a2_w_density, a2_w_cohesion, a2_w_loc, a2_w_seq = 0.75, 0.05, 0.15, 0.05

    # 扩展时定位策略
    loc_mode = "soft"       # "soft" 或 "hard"
    loc_bonus = 0.07        # soft 模式下：同位点加成（乘法 1+loc_bonus）

    # 序列扩展门槛/加成
    seq_eta   = 0.20        # 候选与核心序列原型的余弦 ≥ seq_eta 才加成
    seq_bonus = 0.06        # 乘法加成幅度（1+seq_bonus）

    print(f"[INFO] use_a2={use_a2}, alpha={args.alpha}, a2_min_coh={a2_min_coh}")
    print(f"[INFO] use_a3={use_a3}, gamma={args.gamma}, topk={args.intent_topk}")
    print(f"[INFO] use_a4_fuse={use_a4_fuse}, use_a4_core={use_a4_core}, use_a4_expand={use_a4_expand}")
    print(f"[INFO] use_seq_fuse={use_seq_fuse}, use_seq_core={use_seq_core}, use_seq_expand={use_seq_expand}")
    print(f"[INFO] beta_cos/hyp/loc/seq={beta_cos}/{beta_hyp}/{beta_loc}/{beta_seq}")
    print(f"[INFO] A2-weights d/c/loc/seq={a2_w_density}/{a2_w_cohesion}/{a2_w_seq}")
    print(f"[INFO] loc_mode={loc_mode}, loc_bonus={loc_bonus}")
    print(f"[INFO] seq_eta={seq_eta}, seq_bonus={seq_bonus}")
    print(f"[INFO] filter_before_cliques={filt_thr}, thr={filt_thr}, topk={filt_topk}, mutual={filt_mutual}")
    print(f"[INFO] adaptive_fuse={adaptive_fuse_flag}, tau_w={tau_w_local}, tau_a={tau_a_local}")
    print(f"[INFO] A3 gates: eta_intent={a3_eta_intent}, sup_thr={a3_sup_thr}, sup_ratio={a3_sup_ratio}")

    # 真正调用 DPCMNE（其余参数完全沿用你原来的设置/来源于 args）
    DPCMNE(
        PPI_file=args.input,
        emd_file=args.emd,
        extension_thres=args.thres,
        result_file=(result_file or args.output),
        ref=args.ref,
        # A1（超图）
        hyperedges_txt=args.hyperedges,
        node_id_tsv=args.node_ids,
        beta=args.beta,
        adaptive_fuse=adaptive_fuse_flag, tau_w=tau_w_local, tau_a=tau_a_local,
        filter_before_cliques=filter_before_cliques,
        filt_thr=filt_thr, filt_topk=filt_topk, filt_mutual=filt_mutual,  # 注意：这里是 filt_thr
        # A2
        use_a2=use_a2, alpha=args.alpha, a2_min_coh=a2_min_coh,
        # A3（新版已启用节点空间 + 门控 + 乘法微调）
        use_a3=use_a3, gamma=args.gamma, intent_topk=args.intent_topk,
        edge_emb_file=args.edge_emb,
        a3_eta_intent=a3_eta_intent, a3_sup_thr=a3_sup_thr, a3_sup_ratio=a3_sup_ratio,
        # ===== A4（SCL） =====
        scl_file=args.scl,
        use_a4_fuse=use_a4_fuse, use_a4_core=use_a4_core, use_a4_expand=use_a4_expand,
        # ===== A5（SEQ-CSV）=====
        seq_file=args.seq,
        use_seq_fuse=use_seq_fuse, use_seq_core=use_seq_core, use_seq_expand=use_seq_expand,
        # 融合与权重
        beta_cos=beta_cos, beta_hyp=beta_hyp, beta_loc=beta_loc, beta_seq=beta_seq,
        a2_w_density=a2_w_density, a2_w_cohesion=a2_w_cohesion, a2_w_loc=a2_w_loc, a2_w_seq=a2_w_seq,
        loc_mode=loc_mode, loc_bonus=loc_bonus,
        seq_eta=seq_eta, seq_bonus=seq_bonus
    )


def _with_suffix(path_str: str, tau_w: float, tau_a: float) -> str:
    """在输出文件名中添加 _tw{:.1f}_ta{:.1f} 后缀。"""
    p = Path(path_str)
    stem = p.stem
    suf = p.suffix  # 包括 .txt
    return str(p.with_name(f"{stem}_tw{tau_w:.1f}_ta{tau_a:.1f}{suf}"))


def sweep_tau_full_grid(args):
    """
    完整网格遍历：
      tau_w ∈ {0.1, 0.2, ..., 1.0}
      tau_a ∈ {0.1, 0.2, ..., 1.0}
    共 100 组，每组输出独立文件。
    """
    count = 0
    for tw in _frange_01_step():
        for ta in _frange_01_step():
            out_path = _with_suffix(args.output, tw, ta)
            print(f"\n[SWEEP] Run {count+1:03d}/100 with tau_w={tw:.1f}, tau_a={ta:.1f} -> {out_path}")
            run_single(args, adaptive_fuse=True, tau_w=tw, tau_a=ta, result_file=out_path)
            count += 1
    print(f"\n[SWEEP] Completed. Total runs: {count}")


# ===== 新增：程序内直接调用的便捷 API =====
def build_args(**overrides):
    """
    基于默认参数构造一个 args，可用关键字覆盖。
    例：args = build_args(output='E:/xxx/out.txt', thres=0.35)
    """
    args = parse_args([])      # 先拿到默认值
    for k, v in overrides.items():
        if hasattr(args, k):
            setattr(args, k, v)
        else:
            raise AttributeError(f"Unknown arg '{k}'")
    return args

def run_programmatic(sweep=False, **overrides):
    """
    在代码里直接跑：
        run_programmatic(sweep=True)               -> 跑 100 组
        run_programmatic(sweep=False, tau_w=0.3)   -> 单次，覆盖默认阈值
    你也可以覆盖任何 parse_args 里的参数，例如 input/output/ref 等。
    """
    args = build_args(**overrides)
    args.sweep = bool(sweep)
    if args.sweep:
        sweep_tau_full_grid(args)
    else:
        # 单次时允许通过 overrides 传 tau_w/tau_a；没传就用默认 0.20/0.05
        tau_w = overrides.get('tau_w', 0.20)
        tau_a = overrides.get('tau_a', 0.05)
        run_single(args, adaptive_fuse=True, tau_w=tau_w, tau_a=tau_a, result_file=args.output)


def main(args):
    if args.sweep:
        sweep_tau_full_grid(args)
    else:
        # 保持与原先完全一致的单次运行
        run_single(args, adaptive_fuse=True, tau_w=0.20, tau_a=0.05, result_file=args.output)


if __name__ == '__main__':
    # A) 单次（保持默认阈值）
    # main(parse_args([]))

    # B) 网格 sweep（100 组）
    main(parse_args(['--sweep']))

