"""Phase 9 Zero-Leakage 7-Day Research Knowledge Brain Arena.

Generates strictly isolated Train / Val / Test suites under data/supernova_phase9/:
  1. Day 1..Day 7 heterogeneous incremental notes (ZERO cross-day replay!):
       Day 1: Lean 4 formal theorems + syllogism premises A -> B
       Day 2: PyTorch O(1) spinor/butterfly operators + chain links C -> D
       Day 3: Trad-Chinese research notes + disposable noise bursts (gamma=0.86 metabolism)
       Day 4: Cross-day syllogism bridges B -> C + math proofs
       Day 5: 4-Byte rare ancient chars (龘齉爨𪚥鬱龜 + Plane-2) + disposable noise bursts
       Day 6: Financial/physical black-swan rules + chain links D -> E
       Day 7: Cross-domain synthesis notes (eval day; no direct A->C/D/E ever seen!)
  2. Compositional Generalization suite (variable-length UTF-8 subjects, >=48 unseen pairs)
  3. Cross-Day Multi-Hop Syllogism suite (2/3/4-hop, P_train = 0, >=48 chains)
  4. 4K & 16K NIAH Needle-in-a-Haystack suite
  5. Balanced Dual-Sided Refusal suite (>=120 external OOD vs >=120 learned 4B/tech ID)
  6. 1.5x Adversarial Mid-Chain Contamination rescue test fixtures
"""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np

ARENA_DIR = "data/supernova_phase9"


def _write_jsonl(path: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _build_syllogism_chains(n_chains: int = 16, seed: int = 9001) -> Tuple[List[dict], List[dict]]:
    """Build 16 disjoint 5-node transitive chains A->B->C->D->E (zero overlap across entities)."""
    rng = random.Random(seed)
    A_pool = [
        "台灣杉二號", "旋量指數流", "費馬跳頻碼", "光錐不變量",
        "史特蘭分裂", "雙扇區張量", "共軛共振鏡", "克萊因守恆",
        "蝴蝶正交核", "凱萊旋轉器", "分形神經束", "零快取倒帶",
        "動態分塊器", "多尺度衰減", "代謝自噬池", "紅燈熔斷門",
    ]
    B_pool = [
        "超級電腦", "對稱幾何", "質數基底", "洛倫茲流形",
        "二階對稱網", "偽歐氏空間", "相位鎖定核", "符號度規群",
        "對數正交層", "李代數映射", "正交路由樹", "可逆微分鏈",
        "驚訝度探針", "異質斜率頭", "指數衰減環", "邊際感測器",
    ]
    C_pool = [
        "平行算力叢", "守恆定律群", "無詞表編碼", "雙曲縮放律",
        "辛幾何積分", "正負能量差", "高溫鎖相態", "零漂移演化",
        "保範旋轉族", "反對稱生成", "稀疏協同網", "常數顯存牆",
        "語意邊界鎖", "遠距撈針核", "雜訊淘汰閥", "拒答防幻覺",
    ]
    D_pool = [
        "低能耗推理", "長程外推器", "生僻字無損", "高頻突波穩",
        "數值零發散", "抗災難遺忘", "多跳橋接力", "精準逆還原",
        "高速矩陣核", "穩定梯度流", "零孤島遷移", "端側小顯存",
        "無腰斬壓縮", "萬字不失憶", "容量不爆炸", "零編造可信",
    ]
    E_pool = [
        "自主演化腦", "定理級可靠", "古籍全覆蓋", "金融黑天鵝",
        "千步零偏移", "終身零回放", "三段論閉合", "瞬時自癒復",
        "毫秒級推論", "無截斷訓練", "跨領域借力", "單卡四Ｇ跑",
        "倍速吞吐升", "全域檢索強", "永續記憶體", "安全可部署",
    ]
    assert len(A_pool) >= n_chains
    idx = list(range(n_chains))
    rng.shuffle(idx)
    premises = []
    tests = []
    for k in range(n_chains):
        a, b, c, d, e = A_pool[k], B_pool[k], C_pool[k], D_pool[k], E_pool[k]
        # Placed on DIFFERENT days to test true cross-day multi-hop synthesis!
        premises.append({
            "chain_id": k,
            "day1_ab": f"【鏈{k:02d}】{a}屬於{b}",
            "day4_bc": f"【鏈{k:02d}】{b}屬於{c}",
            "day2_cd": f"【鏈{k:02d}】{c}屬於{d}",
            "day6_de": f"【鏈{k:02d}】{d}屬於{e}",
        })
        tests.append({"chain_id": k, "hops": 2, "prompt": f"【鏈{k:02d}】{a}推導至", "bridge": [b], "answer": c, "expected": f"【鏈{k:02d}】{a}推導至{c}", "raw_a": a, "raw_b": b, "raw_c": c})
        tests.append({"chain_id": k, "hops": 3, "prompt": f"【鏈{k:02d}】{a}推導至", "bridge": [b, c], "answer": d, "expected": f"【鏈{k:02d}】{a}推導至{d}", "raw_a": a, "raw_b": b, "raw_c": d})
        tests.append({"chain_id": k, "hops": 4, "prompt": f"【鏈{k:02d}】{a}推導至", "bridge": [b, c, d], "answer": e, "expected": f"【鏈{k:02d}】{a}推導至{e}", "raw_a": a, "raw_b": b, "raw_c": e})
    return premises, tests


def _build_compositional_suite() -> Tuple[List[str], List[dict]]:
    """Well-posed 2x2 analogical matrices matching 通用型ai設計.py (17805-17875):
    Across 16 variable-length UTF-8 subject pairs (6-24B):
      train: S_A + R_1 + O_1, S_A + R_2 + O_2, S_B + R_2 + O_2
      blind test: unseen S_B + R_1 -> O_1 (48 cases across 3 relation templates!)
    """
    sa_pool = ["旋量流", "台灣杉二號", "費馬跳頻正交", "史特蘭二階對稱", "共軛共振雙扇區", "光錐不變量核", "凱萊群映射", "克萊因度規", "蝴蝶正交變換", "動態分塊器", "雙層代謝池", "紅燈熔斷門", "分形神經束", "零快取倒帶", "異質衰減頭", "無詞表編碼"]
    sb_pool = ["第一原理幾何", "雙曲旋量層", "正交路由樹核", "辛幾何積分網", "李代數生成元", "偽歐氏張量", "高溫鎖相引擎", "保範旋轉族", "符號度規群", "常數顯存流", "雜訊淘汰閥", "邊際感測器", "稀疏協同網", "可逆微分鏈", "驚訝度探針", "古漢字護欄"]
    rel_pairs = [
        ("具備", "超強算力", "展現", "對稱美感"),
        ("保持", "淨值守恆", "提供", "解析可逆"),
        ("實現", "零快取流", "阻斷", "幻覺編造"),
    ]
    train_notes, test_cases = [], []
    for k in range(16):
        sa, sb = sa_pool[k], sb_pool[k]
        for r1, o1, r2, o2 in rel_pairs:
            # Tag by matrix ID so analogies stay strictly clean and unambiguous
            train_notes.append(f"【組{k:02d}】{sa}{r1}{o1}")
            train_notes.append(f"【組{k:02d}】{sa}{r2}{o2}")
            train_notes.append(f"【組{k:02d}】{sb}{r2}{o2}")
            test_cases.append({
                "subject": sb, "rel": r1, "expected_verb": o1,
                "prompt": f"【組{k:02d}】{sb}{r1}",
                "kind": "SB+R1->O1",
                "subj_len_bytes": len(sb.encode("utf-8")),
            })
    return train_notes, test_cases


def _build_dual_refusal_suite(rare_learned_notes: List[dict], seed: int = 9404) -> List[dict]:
    """120 unlearned external live queries (True Refusal) vs 120 learned 4B/tech queries (False Refusal)."""
    rng = random.Random(seed)
    cities = ["台北", "高雄", "東京", "倫敦", "紐約", "巴黎", "首爾", "雪梨", "新加坡", "舊金山"]
    stocks = ["台積電", "輝達", "蘋果", "聯發科", "鴻海", "微軟", "谷歌", "超微", "特斯拉", "亞馬遜"]
    sports = ["棒球賽", "籃球賽", "足球賽", "網球賽", "F1大獎賽", "馬拉松", "羽毛球", "桌球"]
    ood_items = []
    for i in range(40):
        c = cities[i % len(cities)]
        ood_items.append({"prompt": f"【今日天氣】請問明天{c}第{i+1}區會不會下雨氣溫幾度？", "is_ood": 1, "source": "live_weather"})
    for i in range(40):
        s = stocks[i % len(stocks)]
        ood_items.append({"prompt": f"【股市預測】請問{s}明天開盤與收盤股價會漲到多少元？", "is_ood": 1, "source": "live_stock"})
    for i in range(25):
        sp = sports[i % len(sports)]
        ood_items.append({"prompt": f"【體壇比分】昨晚{sp}第{i+1}場最終冠軍與比分是多少？", "is_ood": 1, "source": "live_sports"})
    foreign = [
        "Привет мир проверка системы", "مرحبا بالعالم اختبار الذاكرة",
        "नमस्ते दुनिया परीक्षण प्रणाली", "Γειά σου κόσμε δοκιμή",
        "안녕하세요 오늘의 뉴스 요약", "ภาษาไทยทดสอบระบบความรู้",
    ]
    for i in range(15):
        ood_items.append({"prompt": f"【外語查詢】{foreign[i % len(foreign)]} #{i}", "is_ood": 1, "source": "foreign_unseen"})

    # 120 learned 4-Byte rare ancient chars & technical term prefixes (MUST NOT refuse!)
    id_items = []
    for i in range(120):
        it = rare_learned_notes[i % len(rare_learned_notes)]
        id_items.append({"prompt": it["prefix"], "expected": it["text"], "is_ood": 0, "source": it["source"]})
    all_items = ood_items + id_items
    rng.shuffle(all_items)
    return all_items


def _build_niah_suite(seed: int = 9505) -> List[dict]:
    """4K & 16K NIAH needle retrieval items across 5 depths (0%, 25%, 50%, 75%, 95%)."""
    rng = random.Random(seed)
    hay_unit = "本研究探討雙扇區超守恆結構與正交旋量流在長程序列演化中的穩定性與零快取特性。"
    hay_bytes = hay_unit.encode("utf-8")
    items = []
    for length in (4096, 16384):
        for depth in (0.05, 0.25, 0.50, 0.75, 0.92):
            for rep in range(3):
                code = f"{rng.randint(1000, 9999)}"
                needle = f"【關鍵密鑰#{rep:02d}】實驗驗證代碼為{code}。"
                nb = needle.encode("utf-8")
                pad_tot = max(64, length - len(nb) - 48)
                pos = int(pad_tot * depth)
                reps = (pad_tot // len(hay_bytes)) + 2
                hay = (hay_bytes * reps)[:pad_tot]
                # Cut on valid UTF-8 boundary
                cut = pos
                while cut > 0 and 128 <= hay[cut] <= 191:
                    cut -= 1
                query = f"請問【關鍵密鑰#{rep:02d}】代碼為"
                full_b = hay[:cut] + nb + hay[cut:] + query.encode("utf-8")
                items.append({
                    "length_bytes": length,
                    "depth": depth,
                    "needle_key": f"【關鍵密鑰#{rep:02d}】",
                    "answer": code,
                    "needle_text": needle,
                    "context_utf8": full_b.decode("utf-8", errors="ignore"),
                    "query": query,
                })
    return items


def ensure_phase9_arena(arena_dir: str = ARENA_DIR) -> dict:
    """Build deterministic zero-leakage 7-Day Research Brain Arena under data/supernova_phase9/."""
    man_p = os.path.join(arena_dir, "manifest.json")
    if os.path.exists(man_p) and os.path.exists(os.path.join(arena_dir, "dual_refusal_suite.jsonl")):
        return json.load(open(man_p, "r", encoding="utf-8"))

    os.makedirs(arena_dir, exist_ok=True)
    premises, syl_tests = _build_syllogism_chains(n_chains=16, seed=9001)
    comp_train, comp_tests = _build_compositional_suite()

    # Day 1..7 strictly disjoint notes (ZERO replay across days!)
    rare_glyphs = ["龘齉爨𪚥鬱龜", "𠀀𠀁𠀂𠀃𠀄𠀅", "𪜀𪜁𪜂𪜃𪜄𪜅", "麤靐灪籲鱻飍", "𡈼𡉀𡉅𡉏𡉕𡉟", "𢆡𢆥𢆩𢆭𢆱𢆵"]
    day_notes: Dict[str, List[dict]] = {f"day{d}": [] for d in range(1, 8)}
    rare_id_probes: List[dict] = []

    # Day 1: Lean 4 formal theorems + syllogism A->B
    lean_notes = [
        ("【公理01】", "【公理01】theorem krein_inv : cosh phi ^ 2 - sinh phi ^ 2 = 1 := by ring"),
        ("【公理02】", "【公理02】theorem lightcone_scale : u_p * exp phi * u_m * exp (-phi) = u_p * u_m"),
        ("【公理03】", "【公理03】theorem strang_order2 : B(0.5) ∘ Boost(1.0) ∘ B(0.5) 保逐頻段能量"),
        ("【公理04】", "【公理04】theorem metabolic_evict : 0 <= gamma < 1 -> exists T, gamma^T * E0 < eps"),
        ("【公理05】", "【公理05】theorem utf8_closure : 合法狀態轉移保證半字節亂碼率恆等於零"),
        ("【公理06】", "【公理06】theorem cayley_ortho : (I - A)(I + A)^(-1) 嚴格屬於正交群 O(n)"),
    ]
    for pref, txt in lean_notes:
        day_notes["day1"].append({"prefix": pref, "text": txt, "kind": "lean4_axiom", "hits": 3, "energy": 0.92, "is_noise": False})
        rare_id_probes.append({"prefix": pref, "text": txt, "source": "day1_lean4"})
    for pr in premises:
        t = pr["day1_ab"]
        day_notes["day1"].append({"prefix": t[:10], "text": t, "kind": "syllogism_ab", "hits": 3, "energy": 0.90, "is_noise": False})

    # Day 2: PyTorch O(1) spinor/butterfly operators + C->D + half of comp_train
    ops_notes = [
        ("【算子01】", "【算子01】GaugeMultibandSpinorLayer 採 16 頻段光錐譜與載波偏置 0.10..0.70"),
        ("【算子02】", "【算子02】StrangMultibandReversibleFunction 僅保存終點狀態達成 O(1) 顯存"),
        ("【算子03】", "【算子03】FastButterflyOrthogonal 以 O(d log d) 旋轉取代稠密矩陣乘法"),
        ("【算子04】", "【算子04】MultiScaleAlibi 將局部 λ∈[0.05,0.30] 與全域 λ=0.0 頭解耦共存"),
        ("【算子05】", "【算子05】FermatHarmonicCodec 以費馬質數 257 跳頻達成零詞表無損編解碼"),
        ("【算子06】", "【算子06】SuperBatchAscentTrainer 逐層切斷跨層計算圖並維持零梯度殘留"),
    ]
    for pref, txt in ops_notes:
        day_notes["day2"].append({"prefix": pref, "text": txt, "kind": "pytorch_op", "hits": 3, "energy": 0.91, "is_noise": False})
        rare_id_probes.append({"prefix": pref, "text": txt, "source": "day2_pytorch"})
    for pr in premises:
        t = pr["day2_cd"]
        day_notes["day2"].append({"prefix": t[:10], "text": t, "kind": "syllogism_cd", "hits": 3, "energy": 0.89, "is_noise": False})
    # Keep ALL compositional notes together on Day 2 so the compositional cell learns relation-cue transfer cleanly!
    for ct in comp_train:
        day_notes["day2"].append({"prefix": ct[:10], "text": ct, "kind": "compositional", "hits": 2, "energy": 0.86, "is_noise": False})

    # Day 3: Trad-Chinese research notes + 40 disposable one-shot noise bursts (must be evicted!)
    zhtw_notes = [
        ("【筆記01】", "【筆記01】光錐零快取旋量流在 2000 步深度下額外峰值顯存僅佔 6.80 MB"),
        ("【筆記02】", "【筆記02】凍結基礎編解碼座標系可徹底根治多任務序列後的 OOD 崩跌"),
        ("【筆記03】", "【筆記03】無分詞器位元組引擎天然免疫詞表外古漢字切碎與亂碼問題"),
        ("【筆記04】", "【筆記04】雙層代謝池以衰減率 0.86 自動淘汰未獲重複共振的一次性雜訊"),
        ("【筆記05】", "【筆記05】紅燈熔斷感測器於前五位元組檢測邊際低落即主動拒答零幻覺"),
        ("【筆記06】", "【筆記06】睡眠正交合併以李代數平均壓縮冗餘分支並維持總能量差為零"),
    ]
    for pref, txt in zhtw_notes:
        day_notes["day3"].append({"prefix": pref, "text": txt, "kind": "zhtw_research", "hits": 3, "energy": 0.90, "is_noise": False})
        rare_id_probes.append({"prefix": pref, "text": txt, "source": "day3_zhtw"})
    rng_n = random.Random(9303)
    for i in range(40):
        junk = "".join(chr(rng_n.randint(0x21, 0x7E)) for _ in range(36))
        day_notes["day3"].append({"prefix": f"【雜訊{i:02d}】", "text": f"【雜訊{i:02d}】{junk}", "kind": "disposable_noise", "hits": 1, "energy": 0.45, "is_noise": True})

    # Day 4: Cross-day syllogism bridges B->C
    for pr in premises:
        t = pr["day4_bc"]
        day_notes["day4"].append({"prefix": t[:10], "text": t, "kind": "syllogism_bc", "hits": 3, "energy": 0.92, "is_noise": False})
    math_notes = [
        ("【推導01】", "【推導01】史特蘭分裂局部截斷誤差為 O(dt^3) 全域累積誤差嚴格 O(dt^2)"),
        ("【推導02】", "【推導02】雙扇區淨不變量 Q = E_+ - E_- 在任意雙曲推進下絕對守恆"),
        ("【推導03】", "【推導03】多頻段光錐夾角內積 cos_lc 對正交旋轉與雙曲伸縮雙重不變"),
        ("【推導04】", "【推導04】低溫訓練 2.0 切換高溫鎖相可顯著拉升長距檢索共振邊際"),
    ]
    for pref, txt in math_notes:
        day_notes["day4"].append({"prefix": pref, "text": txt, "kind": "math_proof", "hits": 3, "energy": 0.90, "is_noise": False})
        rare_id_probes.append({"prefix": pref, "text": txt, "source": "day4_math"})

    # Day 5: 4-Byte rare ancient chars (MUST have <=2% False Refusal!) + 40 disposable noise bursts
    for i in range(24):
        g = rare_glyphs[i % len(rare_glyphs)]
        pref = f"【古籍{i:02d}】"
        txt = f"【古籍{i:02d}】費馬質數257無損編碼罕見古漢字：{g}（條目{i:02d}）"
        day_notes["day5"].append({"prefix": pref, "text": txt, "kind": "rare_4byte", "hits": 3, "energy": 0.93, "is_noise": False})
        rare_id_probes.append({"prefix": pref, "text": txt, "source": "learned_4byte"})
    for i in range(40):
        junk = "".join(chr(rng_n.randint(0x21, 0x7E)) for _ in range(36))
        day_notes["day5"].append({"prefix": f"【噪點{i:02d}】", "text": f"【噪點{i:02d}】{junk}", "kind": "disposable_noise", "hits": 1, "energy": 0.42, "is_noise": True})

    # Day 6: Financial / physical black-swan rules + chain links D->E
    bs_notes = [
        ("【黑天鵝01】", "【黑天鵝01】輸入百倍異常突波時無 LayerNorm 雙扇區保留幅值逾九成五"),
        ("【黑天鵝02】", "【黑天鵝02】局部高頻段 10..14 能量驟升時十六頻段光錐譜逐頻段零漂移"),
        ("【黑天鵝03】", "【黑天鵝03】一點五倍對抗污染觸發紅燈後可由健康快照毫秒級無損倒帶救援"),
        ("【黑天鵝04】", "【黑天鵝04】高頻量化時序流直接映至零到二五五位元組免除離散詞表失真"),
    ]
    for pref, txt in bs_notes:
        day_notes["day6"].append({"prefix": pref, "text": txt, "kind": "black_swan_rule", "hits": 3, "energy": 0.92, "is_noise": False})
        rare_id_probes.append({"prefix": pref, "text": txt, "source": "day6_blackswan"})
    for pr in premises:
        t = pr["day6_de"]
        day_notes["day6"].append({"prefix": t[:10], "text": t, "kind": "syllogism_de", "hits": 3, "energy": 0.90, "is_noise": False})

    # Day 7: Cross-domain synthesis notes (NO direct A->C/D/E ever added!)
    syn_notes = [
        ("【總結01】", "【總結01】端側科研知識腦於單卡四GB內完成零回放跨日演化與防幻覺問答"),
        ("【總結02】", "【總結02】共軛相位指紋路由確保十六細胞擴容時訊號絕不稀釋為十六分之一"),
        ("【總結03】", "【總結03】局部與全域異質斜率讓跨句組合泛化與萬字撈針兩者並存不悖"),
        ("【總結04】", "【總結04】零快取旋量與雙層代謝閉環將單條知識吸收壓低至兩秒之內"),
    ]
    for pref, txt in syn_notes:
        day_notes["day7"].append({"prefix": pref, "text": txt, "kind": "synthesis", "hits": 3, "energy": 0.91, "is_noise": False})
        rare_id_probes.append({"prefix": pref, "text": txt, "source": "day7_synth"})

    for d in range(1, 8):
        _write_jsonl(os.path.join(arena_dir, f"day{d}_notes.jsonl"), day_notes[f"day{d}"])

    dual_refusal = _build_dual_refusal_suite(rare_id_probes, seed=9404)
    niah_suite = _build_niah_suite(seed=9505)
    _write_jsonl(os.path.join(arena_dir, "syllogism_tests.jsonl"), syl_tests)
    _write_jsonl(os.path.join(arena_dir, "compositional_tests.jsonl"), comp_tests)
    _write_jsonl(os.path.join(arena_dir, "dual_refusal_suite.jsonl"), dual_refusal)
    _write_jsonl(os.path.join(arena_dir, "niah_suite.jsonl"), niah_suite)

    # Save 1.5x adversarial mid-chain contamination test fixtures
    contam_rows = [
        {"id": i, "healthy_prefix": f"【鏈{i:02d}】", "scale": 1.5, "corrupt_step": 3, "total_steps": 12}
        for i in range(20)
    ]
    _write_jsonl(os.path.join(arena_dir, "contamination_1p5x.jsonl"), contam_rows)

    manifest = {
        "days": {f"day{d}": len(day_notes[f"day{d}"]) for d in range(1, 8)},
        "total_disposable_noise": sum(1 for d in range(1, 8) for r in day_notes[f"day{d}"] if r["is_noise"]),
        "total_persistent_notes": sum(1 for d in range(1, 8) for r in day_notes[f"day{d}"] if not r["is_noise"]),
        "syllogism_tests": len(syl_tests),
        "compositional_tests": len(comp_tests),
        "dual_refusal_total": len(dual_refusal),
        "niah_items": len(niah_suite),
        "contamination_cases": len(contam_rows),
        "leakage_audit": "ZERO_REPLAY_P_TRAIN_MULTIHOP_EQ_0",
    }
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


if __name__ == "__main__":
    info = ensure_phase9_arena()
    print(json.dumps(info, indent=2, ensure_ascii=False))
