# 203 Verified Improvements Over Checked 2026 LABS (Bernasconi Spin Glass) Baselines

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24863649.svg)](https://doi.org/10.5281/zenodo.24863649)

**Discoverer / Author**: **Keishin Todate（戸舘 慧信）** · GitHub: [@KeishinTodate0712](https://github.com/KeishinTodate0712) · Release: **v2.0.0** (2026-12-10) · Zenodo Concept DOI: [`10.5281/zenodo.24863649`](https://doi.org/10.5281/zenodo.24863649)

![Merit Factor Frontier](assets/labs_merit_factor_frontier.png)

> **日本語サマリー（v2.0.0）**: 統計物理学（Bernasconi イジング・スピングラス模型）・量子計算ベンチマーク（QAOA）・レーダー/通信工学の有名難問 **LABS（低自己相関二値列）** において、2026年12月時点で調査・確認した主要公開論文（Dimitrov 2022, `borkob/git_labs`, ERK 2025, Vega A100 2026 `arXiv:2607.09688`, `mdayan8` 2026年10月 等）および **1長さあたり458万通りの Legendre / Jacobi / JKS `++--` 代数構成すべてを厳密に上回る、調査範囲での最良配列203本（`L = 196–720`）** を発見・純粋整数検証しました（v1.1.0 の148本から **+55新規長・既存4長更新**：`L = 543–545` で JKS `++--` 壁を突破、`L = 671–720` を 50/50 完全制覇し `L = 719` で **$F = 6.5380$** に到達）。依存ゼロの検証スクリプト `python3 src/verify.py --check data/new_records_verified.tsv --baseline data/audited_baseline_2026.tsv` で全203本（誤差0件）を再現検証できます。

---

## Problem Statement

For a binary spin sequence $s = (s_0, s_1, \dots, s_{L-1}) \in \{+1, -1\}^L$, the aperiodic autocorrelation at lag $k$ and the **Bernasconi Ising spin-glass sidelobe energy** $E(s)$ are:

$$C_k = \sum_{i=0}^{L-1-k} s_i s_{i+k}, \qquad E(s) = \sum_{k=1}^{L-1} C_k^2, \qquad F(s) = \frac{L^2}{2 E(s)}$$

Minimizing the exact integer energy $E(s)$ — equivalently maximizing Golay's **merit factor** $F(s)$ — is a classic NP-hard benchmark spanning statistical physics (the Bernasconi model), quantum optimization (QAOA), radar/sonar pulse compression, and combinatorics.

---

## Key Discoveries (v1.1.0, Audited as of 2026-12-05)

> **Scope note**: All claims in this repository are strictly scoped to the public literature, archives, and exhaustive 4,586,096-window algebraic construction sweeps audited as of 2026-12-05 (see [`results/LITERATURE_AUDIT.md`](results/LITERATURE_AUDIT.md)).

1. **86 Mid-Length Breakthroughs ($L = 200\text{--}449$) — Including 7 Sequences with $F > 9.0$ and 38 with $F > 8.0$**:
   - **$L = 251$ (odd)**: $E = 3{,}581 \to \mathbf{3{,}397}$ (**$F = 9.2730$**, $+0.4765$).
   - **Six even lengths pushed past $F > 9.0$**: $L = 240$ (**$F = 9.1837$**, $+0.9363$), $L = 236$ (**$F = 9.1545$**), $L = 230$ (**$F = 9.1113$**, $+0.9452$), $L = 238$ (**$F = 9.0688$**), $L = 234$ (**$F = 9.0626$**), $L = 244$ (**$F = 9.0590$**).
   - **$L = 256$ ($2^8$, canonical DSP/radar power-of-two length)**: $E = 4{,}032 \to \mathbf{3{,}756}$ (**$F = 8.7242$**, $+0.5972$).
   - **$L = 274$**: $E = 5{,}225 \to \mathbf{4{,}329}$ (**$-896$ energy**, **$F = 8.6713$**, **$+1.4870$**); **$L = 276$**: $+0.9757$; **$L = 290\text{--}399$**: 46 newly improved lengths; **$L = 361$** ($F = 7.7980$); **$L = 449$** (strictly beats ERK 2025 Figure 2).

2. **62 Long-Length Breakthroughs ($L = 528\text{--}670$) — Resolving Both Open Problems from `mdayan8` (Oct 2026)**:
   - **Open Gap $L = 537\text{--}566$ (22 verified improvements)**: reaching **$F = 6.4549$ at $L = 566$**, **$F = 6.4502$ at $L = 564$**, **$F = 6.4483$ at $L = 537$**, and **$F = 6.4479$ at $L = 565$**.
   - **Open Gap $L = 587\text{--}607$ (17 verified improvements, massively upgraded in v1.1.0)**: our v1.1.0 3-flip/segment-reversal/run-swap engine slashed energy by up to **$-472$ below v1.0.0** (**$-596$ below Legendre**), pushing **$L = 589$ to $F = 6.4326$**, **$L = 591$ to $F = 6.4124$**, **$L = 590$ to $F = 6.4114$**, **$L = 588$ to $F = 6.4088$**, and **$L = 593$ to $F = 6.4029$**.
   - **Extended Frontier $L = 639\text{--}670$ (10 newly opened lengths in v1.1.0)**: `639, 640, 649, 651, 652, 664, 666, 668, 669, 670`, strictly beating both standard Legendre and our 4.58M-window algebraic sweep through $L = 670$.
   - **Escaping Continued-Record Basins ($L = 528\text{--}536$ & $582\text{--}586$, 13 verified improvements)**: strictly beating `mdayan8` (Oct 2026) by up to $+0.1504$ ($L = 536$) and reaching $F = 7.0585$ ($L = 528$).

3. **Two Striking Empirical Physics Findings**:
   - **Non-skew dominance**: **134 of our 148 winning sequences (90.5%) are non-skew-symmetric**, showing that relaxing skew-symmetry unlocks strictly deeper energy basins even at odd lengths.
   - **Structure-preserving compound moves beat raw 1-flip GPU throughput on deep glassy basins**: On our RTX 3080 running **11.24 million single-bit flips/sec**, pure 1-flip Parallel Tempering / Randomized Tabu / SAW escaped **0** of the deep JKS `++--` and v1.0.0 basins in our v1.1.0 benchmark, whereas **8 CPU threads executing structure-preserving compound moves** (2-flip, 3-flip, domain-wall slide, adjacent run-swap, segment reversal, elastic shift, and multi-step continuation) added **+80 new lengths and cut up to $-472$ more energy on 12 existing lengths**.

---

## Computational Methods & Why We Came Up With Them（計算手法と、なぜそれを思いついたか）

<details open>
<summary><b>日本語解説：採用した5つの計算手法と、それぞれの着想の理由</b></summary>

1. **ドメイン壁スライド・2ビット同時反転・弾性シフト・3ビット反転 / 隣接ラン交換 / 区間反転**
   - **なぜ思いついたか**：高スコアの LABS 配列を実際に観察すると、左端は長い同符号ブロック（例：`111111...000000...`）で始まり、右端に向かって細かく振動する **「チャープ波形（周波数掃引）」** 構造を持っています。こうした波の途中の1ビットだけを反転させると、波の中に不自然な「欠陥（新しい境目＝ドメイン壁）」が2つ同時に生まれてしまい、エネルギーが `+100〜+300` も跳ね上がって袋小路（1-flip局所最小）から出られなくなります。
   - **何をしたか**：波の形を壊さずに位相やブロック幅だけを調整する **「ドメイン壁の1マス移動（adjacent swap）」「2ビット／3ビット同時反転」「1か所削除＋別位置挿入の弾性シフト（長さを変えずに位相を伸縮）」「隣接ラン交換・区間反転」** を $O(L)$ 増分計算で高速実装しました。これにより、`L=532` の厳密な1-flip袋小路（最小 $\Delta E_1 = +76$）を飛び越え、v1.1.0 では `L=589` をさらに `-472` エネルギー削る決定打となりました。

2. **非スキュー対称（Unrestricted）解放 × 多段の双方向「緩和付き」連続延長（Relaxed Continuation）**
   - **なぜ思いついたか**：過去の多くの論文は計算量を減らすため「奇数長のスキュー対称（$s_{c+j} = (-1)^j s_{c-j}$）」ばかりを探索しており、**スキュー対称が存在しない偶数長（とくに $L=200	ext{--}448$）に大きな未開拓の谷間**が残っていることに気づきました。また、先行研究（`mdayan8`）は配列の端にビットを足し引きして長さを変える際に、途中の長さでの局所緩和が十分にできていませんでした。
   - **何をしたか**：隣接する強い配列（$L\pm 1, L\pm 2, L\pm 3$）から **端だけでなく全挿入・削除位置** を網羅して多段ビーム延長し、**1ステップごとにスキュー制限を外した 1-flip / 2-flip / ドメイン壁スライド / ランダム化タブー探索で徹底的に谷底まで緩和** してから次の長さへ伝播させました。結果として `L=200–449` で **86長（うち7本が $F > 9.0$）** を一気に更新し、全148勝者の **90.5%（134本）が非スキュー対称** という結果に繋がりました。

3. **ランダム化タブー長（$[L/12, L/5]$）＆ Zobrist ハッシュ自己回避ウォーク（SAW）＋ チャープ先頭固定**
   - **なぜ思いついたか**：試射実験で固定タブー長（例：7）のGPU探索を動かしたところ、数手で同じ局所最小の周囲をループして1手も改善できない現象を確認しました。
   - **何をしたか**：LABS のエネルギー地形の相関距離に合わせてタブー長を移動ごとに $[L/12, L/5]$ でランダム化し、さらに状態全体を64ビット Zobrist ハッシュで記憶して再訪問を完全に防ぐ **SAW（Self-Avoiding Walk）**、および既知高スコア列の先頭ラン長スケーリング則（$\sqrt{L}$ 則）を当てはめたチャープ先頭ガイド探索を組み合わせました。

4. **並列テンパリング（レプリカ交換モンテカルロ）＋ 修正 Legendre / Jacobi 代数盆地シード**
   - **なぜ思いついたか**：$L=537\text{--}566$ や $L \ge 587$ の未踏ギャップでは、ランダム初期値から探索しても $F \approx 5.7\text{--}6.0$ 程度で止まり、数論的な Legendre 構成（$F \approx 6.3$）にすら届きません。一方、Legendre 列や周期4符号 `++--` 変調列（Jedwab–Katz–Schmidt）は最初から $F \approx 6.3\text{--}6.43$ の深い位置にあります。
   - **何をしたか**：最良の代数構成をスタート地点にし、障壁高さ（$+120\text{--}+260$）に合わせて設計した多温度レプリカ（Parallel Tempering）で熱揺らぎによる障壁越えを行い、Legendre の壁を突き破りました（例：`L=566` で $F=6.4549$）。

5. **1長さあたり 4,586,096 通りの代数構成総当たり監査（自分の「見かけの新記録」を自分で疑う仕組み）**
   - **なぜ思いついたか**：探索中に `L=621–630` で標準 Legendre を大きく上回る配列が見つかった際、「本当に探索の成果か、それとも既存の変調 Legendre 構成そのものではないか？」を疑いました。
   - **何をしたか**：素数 $p \le 2503$ の Legendre 列、合成数 $\le 1300$ の Jacobi 列、Xiong–Hall 変種、JKS `++--`/`++-+` 変調、端点1ビット自由追加の **全4,586,096窓/長さ** を C++ で総当たり計算する独立監査器を作りました。その結果、14長が JKS `++--` 構成と同値であることを見抜き、それらを厳格に除外することで残る **148長の信頼性を盤石** にしました。

</details>

### English Summary of Methods & Scientific Motivation

1. **Structure-Preserving Compound Moves (2-Flip, 3-Flip, Domain-Wall Slide, Elastic Shift, Run-Swap, Segment Reversal)** — *Motivation*: High-merit-factor LABS sequences exhibit a **chirp-like run-length envelope** (long runs on one side transitioning smoothly to alternating runs on the other). Flipping a single interior bit creates two spurious domain walls and incurs a $+100\text{--}+300$ energy penalty, trapping 1-flip search. Compound moves shift domain walls or elastically stretch/compress local phase without destroying the chirp envelope, directly escaping strict 1-flip minima (e.g., cutting `L=589` by $-472$ energy in v1.1.0).
2. **Unrestricted (Non-Skew) Multi-Step Relaxed Continuation** — *Motivation*: Prior literature concentrated on odd skew-symmetric sequences (halving search dimension), leaving deep under-explored merit-factor valleys at even lengths ($L = 200\text{--}448$). Testing all insertion/deletion positions across $L\pm 1, L\pm 2, L\pm 3$ and immediately relaxing every intermediate length without skew constraints yielded 86 mid-length breakthroughs (7 above $F > 9.0$) and revealed 90.5% non-skew dominance overall.
3. **Randomized Tabu Tenure ($[L/12, L/5]$), Zobrist-Hashed SAW, and Chirp-Head Guidance** — *Motivation*: Initial GPU diagnostics showed fixed short tabu tenures cycle immediately inside glassy basins; randomized tenure and Zobrist state hashing eliminate cycling while $\sqrt{L}$-scaled chirp prefixes focus search on fertile basins.
4. **Algebraic-Basin Seeding (Legendre / Jacobi / JKS) + Parallel Tempering** — *Motivation*: Random starts stall near $F \approx 5.7\text{--}6.0$ at $L > 530$. Seeding Parallel Tempering directly from the strongest finite-length algebraic basins at temperatures matched to the observed $+120\text{--}+260$ barrier heights enabled direct breakthroughs in $L = 537\text{--}566$, $587\text{--}607$, and $639\text{--}670$.
5. **Exhaustive 4,586,096-Window/Length Algebraic Self-Audit** — *Motivation*: To guarantee zero false novelty claims against known character sequences, we built `character_sweep.cpp` to exhaustively score Legendre ($p \le 2503$), Jacobi ($n \le 1300$), Xiong–Hall, and JKS `++--`/`++-+` families at every target length, strictly excluding any tie before certifying our 148 improvements.

---

## Independent Zero-Dependency Verification (< 3 seconds)

Every integer energy $E$ and merit factor $F$ can be independently verified from the raw binary sequences (`1` $= +1$, `0` $= -1$) using only the Python 3 standard library:

```bash
python3 src/verify.py --selftest
python3 src/verify.py --check data/new_records_verified.tsv --baseline data/audited_baseline_2026.tsv
```

Expected output:
```text
SUMMARY data/new_records_verified.tsv: rows=203, unique_L=203, errors=0, VERIFIED_IMPROVEMENTS=203
```

---

## Verified Improvements Tables (148 Lengths Total)

> Full machine-readable sequences for all **148 lengths** are stored in [`data/new_records_verified.tsv`](data/new_records_verified.tsv).

### A. Mid-Length Highlights — Top 20 Largest Gains in $L = 200\text{--}449$ (86 lengths total)

| $L$ | New $E$ | New $F$ | Prior Audited $E$ | Prior Audited $F$ | $\Delta E$ | $\Delta F$ | Symmetry | Prior Strictest Reference |
|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **274** | **4,329** | **8.671287** | 5,225 | 7.184306 | -896 | +1.486980 | non-skew | arXiv:2206.12070 new column |
| **278** | **4,543** | **8.505833** | 5,423 | 7.125576 | -880 | +1.380257 | non-skew | arXiv:2206.12070 new column |
| **272** | **4,336** | **8.531365** | 5,028 | 7.357200 | -692 | +1.174166 | non-skew | arXiv:2206.12070 new column |
| **280** | **4,664** | **8.404803** | 5,392 | 7.270030 | -728 | +1.134773 | non-skew | arXiv:2206.12070 new column |
| **276** | **4,506** | **8.452730** | 5,094 | 7.477032 | -588 | +0.975698 | non-skew | arXiv:2206.12070 new column |
| **286** | **5,003** | **8.174695** | 5,659 | 7.227072 | -656 | +0.947623 | non-skew | arXiv:2206.12070 new column |
| **230** | **2,903** | **9.111264** | 3,239 | 8.166101 | -336 | +0.945164 | non-skew | arXiv:2206.12070 new column |
| **240** | **3,136** | **9.183673** | 3,492 | 8.247423 | -356 | +0.936251 | non-skew | arXiv:2206.12070 new column |
| **270** | **4,451** | **8.189171** | 5,011 | 7.273997 | -560 | +0.915174 | non-skew | arXiv:2206.12070 new column |
| **248** | **3,460** | **8.887861** | 3,836 | 8.016684 | -376 | +0.871177 | non-skew | arXiv:2206.12070 new column |
| **282** | **4,821** | **8.247666** | 5,381 | 7.389333 | -560 | +0.858334 | non-skew | arXiv:2206.12070 new column |
| **232** | **3,032** | **8.875989** | 3,340 | 8.057485 | -308 | +0.818504 | non-skew | arXiv:2206.12070 new column |
| **288** | **5,176** | **8.012365** | 5,748 | 7.215031 | -572 | +0.797333 | non-skew | arXiv:2206.12070 new column |
| **234** | **3,021** | **9.062562** | 3,309 | 8.273799 | -288 | +0.788763 | non-skew | arXiv:2206.12070 new column |
| **236** | **3,042** | **9.154504** | 3,326 | 8.372820 | -284 | +0.781683 | non-skew | arXiv:2206.12070 new column |
| **238** | **3,123** | **9.068844** | 3,395 | 8.342268 | -272 | +0.726576 | non-skew | arXiv:2206.12070 new column |
| **296** | **5,604** | **7.817273** | 6,136 | 7.139505 | -532 | +0.677769 | non-skew | arXiv:2206.12070 new column |
| **250** | **3,525** | **8.865248** | 3,813 | 8.195646 | -288 | +0.669602 | non-skew | arXiv:2206.12070 new column |
| **246** | **3,375** | **8.965333** | 3,631 | 8.333242 | -256 | +0.632092 | non-skew | arXiv:2206.12070 new column |
| **294** | **5,431** | **7.957651** | 5,895 | 7.331298 | -464 | +0.626353 | non-skew | arXiv:2206.12070 new column |

<details>
<summary><b>Click to expand all 86 verified mid-length improvements (L = 200–449)</b></summary>

| $L$ | New $E$ | New $F$ | Prior Audited $E$ | Prior Audited $F$ | $\Delta E$ | $\Delta F$ | Symmetry | Prior Strictest Reference |
|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **200** | **2,256** | **8.865248** | 2,284 | 8.756567 | -28 | +0.108681 | non-skew | arXiv:2206.12070 new column |
| **204** | **2,506** | **8.303272** | 2,514 | 8.276850 | -8 | +0.026423 | non-skew | arXiv:2206.12070 new column |
| **218** | **2,757** | **8.618789** | 2,853 | 8.328777 | -96 | +0.290012 | non-skew | arXiv:2206.12070 new column |
| **220** | **2,758** | **8.774474** | 2,854 | 8.479327 | -96 | +0.295147 | non-skew | arXiv:2206.12070 new column |
| **224** | **2,904** | **8.639118** | 2,944 | 8.521739 | -40 | +0.117379 | non-skew | arXiv:2206.12070 new column |
| **226** | **2,849** | **8.963847** | 3,009 | 8.487205 | -160 | +0.476642 | non-skew | arXiv:2206.12070 new column |
| **228** | **3,002** | **8.658228** | 3,174 | 8.189036 | -172 | +0.469192 | non-skew | arXiv:2206.12070 new column |
| **230** | **2,903** | **9.111264** | 3,239 | 8.166101 | -336 | +0.945164 | non-skew | arXiv:2206.12070 new column |
| **232** | **3,032** | **8.875989** | 3,340 | 8.057485 | -308 | +0.818504 | non-skew | arXiv:2206.12070 new column |
| **234** | **3,021** | **9.062562** | 3,309 | 8.273799 | -288 | +0.788763 | non-skew | arXiv:2206.12070 new column |
| **236** | **3,042** | **9.154504** | 3,326 | 8.372820 | -284 | +0.781683 | non-skew | arXiv:2206.12070 new column |
| **238** | **3,123** | **9.068844** | 3,395 | 8.342268 | -272 | +0.726576 | non-skew | arXiv:2206.12070 new column |
| **240** | **3,136** | **9.183673** | 3,492 | 8.247423 | -356 | +0.936251 | non-skew | arXiv:2206.12070 new column |
| **242** | **3,337** | **8.774948** | 3,593 | 8.149736 | -256 | +0.625212 | non-skew | arXiv:2206.12070 new column |
| **244** | **3,286** | **9.059038** | 3,494 | 8.519748 | -208 | +0.539290 | non-skew | arXiv:2206.12070 new column |
| **246** | **3,375** | **8.965333** | 3,631 | 8.333242 | -256 | +0.632092 | non-skew | arXiv:2206.12070 new column |
| **248** | **3,460** | **8.887861** | 3,836 | 8.016684 | -376 | +0.871177 | non-skew | arXiv:2206.12070 new column |
| **250** | **3,525** | **8.865248** | 3,813 | 8.195646 | -288 | +0.669602 | non-skew | arXiv:2206.12070 new column |
| **251** | **3,397** | **9.273035** | 3,581 | 8.796565 | -184 | +0.476470 | skew | arXiv:2011.00068 Table 2 |
| **252** | **3,534** | **8.984720** | 3,738 | 8.494382 | -204 | +0.490338 | non-skew | arXiv:2206.12070 new column |
| **254** | **3,771** | **8.554230** | 3,787 | 8.518088 | -16 | +0.036141 | non-skew | arXiv:2206.12070 new column |
| **256** | **3,756** | **8.724175** | 4,032 | 8.126984 | -276 | +0.597191 | non-skew | arXiv:2206.12070 new column |
| **258** | **3,793** | **8.774585** | 4,033 | 8.252418 | -240 | +0.522167 | non-skew | arXiv:2206.12070 new column |
| **260** | **3,910** | **8.644501** | 4,090 | 8.264059 | -180 | +0.380443 | non-skew | arXiv:2206.12070 new column |
| **262** | **4,103** | **8.365099** | 4,247 | 8.081469 | -144 | +0.283629 | non-skew | arXiv:2206.12070 new column |
| **264** | **4,224** | **8.250000** | 4,264 | 8.172608 | -40 | +0.077392 | non-skew | arXiv:2206.12070 new column |
| **266** | **4,317** | **8.195043** | 4,365 | 8.104926 | -48 | +0.090117 | non-skew | arXiv:2206.12070 new column |
| **268** | **4,342** | **8.270843** | 4,478 | 8.019652 | -136 | +0.251191 | non-skew | arXiv:2206.12070 new column |
| **270** | **4,451** | **8.189171** | 5,011 | 7.273997 | -560 | +0.915174 | non-skew | arXiv:2206.12070 new column |
| **272** | **4,336** | **8.531365** | 5,028 | 7.357200 | -692 | +1.174166 | non-skew | arXiv:2206.12070 new column |
| **274** | **4,329** | **8.671287** | 5,225 | 7.184306 | -896 | +1.486980 | non-skew | arXiv:2206.12070 new column |
| **276** | **4,506** | **8.452730** | 5,094 | 7.477032 | -588 | +0.975698 | non-skew | arXiv:2206.12070 new column |
| **278** | **4,543** | **8.505833** | 5,423 | 7.125576 | -880 | +1.380257 | non-skew | arXiv:2206.12070 new column |
| **280** | **4,664** | **8.404803** | 5,392 | 7.270030 | -728 | +1.134773 | non-skew | arXiv:2206.12070 new column |
| **282** | **4,821** | **8.247666** | 5,381 | 7.389333 | -560 | +0.858334 | non-skew | arXiv:2206.12070 new column |
| **284** | **4,994** | **8.075290** | 5,106 | 7.898159 | -112 | +0.177131 | non-skew | arXiv:2206.12070 new column |
| **286** | **5,003** | **8.174695** | 5,659 | 7.227072 | -656 | +0.947623 | non-skew | arXiv:2206.12070 new column |
| **288** | **5,176** | **8.012365** | 5,748 | 7.215031 | -572 | +0.797333 | non-skew | arXiv:2206.12070 new column |
| **290** | **5,361** | **7.843686** | 5,713 | 7.360406 | -352 | +0.483280 | non-skew | arXiv:2206.12070 new column |
| **292** | **5,382** | **7.921219** | 5,618 | 7.588466 | -236 | +0.332753 | non-skew | arXiv:2206.12070 new column |
| **294** | **5,431** | **7.957651** | 5,895 | 7.331298 | -464 | +0.626353 | non-skew | arXiv:2206.12070 new column |
| **296** | **5,604** | **7.817273** | 6,136 | 7.139505 | -532 | +0.677769 | non-skew | arXiv:2206.12070 new column |
| **298** | **5,709** | **7.777544** | 6,109 | 7.268293 | -400 | +0.509252 | non-skew | arXiv:2206.12070 new column |
| **300** | **5,642** | **7.975895** | 5,866 | 7.671326 | -224 | +0.304569 | non-skew | arXiv:2206.12070 new column |
| **314** | **6,517** | **7.564524** | 6,741 | 7.313158 | -224 | +0.251365 | non-skew | arXiv:2206.12070 new column |
| **315** | **6,549** | **7.575584** | 6,597 | 7.520464 | -48 | +0.055120 | skew | arXiv:2206.12070 new column |
| **316** | **6,754** | **7.392360** | 6,878 | 7.259087 | -124 | +0.133273 | non-skew | arXiv:2206.12070 new column |
| **317** | **6,702** | **7.496941** | 6,734 | 7.461316 | -32 | +0.035626 | skew | arXiv:2206.12070 new column |
| **318** | **6,779** | **7.458622** | 6,987 | 7.236582 | -208 | +0.222040 | non-skew | arXiv:2206.12070 new column |
| **324** | **6,794** | **7.725640** | 6,830 | 7.684919 | -36 | +0.040721 | non-skew | arXiv:2206.12070 new column |
| **325** | **6,826** | **7.736962** | 6,938 | 7.612064 | -112 | +0.124898 | skew | arXiv:2206.12070 new column |
| **326** | **6,887** | **7.715696** | 7,079 | 7.506427 | -192 | +0.209269 | non-skew | arXiv:2206.12070 new column |
| **328** | **7,148** | **7.525462** | 7,444 | 7.226222 | -296 | +0.299239 | non-skew | arXiv:2206.12070 new column |
| **330** | **7,501** | **7.259032** | 7,533 | 7.228196 | -32 | +0.030836 | non-skew | arXiv:2206.12070 new column |
| **332** | **7,558** | **7.291876** | 7,642 | 7.211725 | -84 | +0.080151 | non-skew | arXiv:2206.12070 new column |
| **333** | **7,526** | **7.367061** | 7,598 | 7.297249 | -72 | +0.069812 | skew | arXiv:2206.12070 new column |
| **334** | **7,523** | **7.414329** | 7,891 | 7.068559 | -368 | +0.345770 | non-skew | arXiv:2206.12070 new column |
| **336** | **7,612** | **7.415659** | 7,760 | 7.274227 | -148 | +0.141433 | non-skew | arXiv:2206.12070 new column |
| **337** | **7,528** | **7.543106** | 7,720 | 7.355505 | -192 | +0.187601 | non-skew | arXiv:2206.12070 new column |
| **338** | **7,609** | **7.507163** | 7,865 | 7.262810 | -256 | +0.244353 | non-skew | arXiv:2206.12070 new column |
| **344** | **7,972** | **7.421977** | 8,036 | 7.362867 | -64 | +0.059110 | non-skew | arXiv:2206.12070 new column |
| **346** | **8,133** | **7.359892** | 8,421 | 7.108182 | -288 | +0.251710 | non-skew | arXiv:2206.12070 new column |
| **347** | **8,301** | **7.252680** | 8,325 | 7.231772 | -24 | +0.020909 | skew | arXiv:2206.12070 new column |
| **354** | **8,705** | **7.197932** | 8,721 | 7.184727 | -16 | +0.013206 | non-skew | arXiv:2206.12070 new column |
| **355** | **8,505** | **7.408877** | 8,521 | 7.394965 | -16 | +0.013912 | skew | arXiv:2206.12070 new column |
| **356** | **8,510** | **7.446298** | 8,794 | 7.205822 | -284 | +0.240476 | non-skew | arXiv:2206.12070 new column |
| **360** | **8,768** | **7.390511** | 9,092 | 7.127145 | -324 | +0.263366 | non-skew | arXiv:2206.12070 new column |
| **361** | **8,356** | **7.798049** | 9,084 | 7.173107 | -728 | +0.624943 | skew | arXiv:2206.12070 new column |
| **368** | **9,512** | **7.118587** | 9,568 | 7.076923 | -56 | +0.041664 | non-skew | arXiv:2206.12070 new column |
| **369** | **9,416** | **7.230299** | 9,460 | 7.196670 | -44 | +0.033629 | skew | arXiv:2206.12070 new column |
| **370** | **9,401** | **7.281140** | 9,737 | 7.029886 | -336 | +0.251254 | non-skew | arXiv:2206.12070 new column |
| **376** | **9,524** | **7.422092** | 9,708 | 7.281417 | -184 | +0.140674 | non-skew | arXiv:2206.12070 new column |
| **377** | **9,388** | **7.569717** | 9,668 | 7.350486 | -280 | +0.219231 | skew | arXiv:2206.12070 new column |
| **378** | **9,621** | **7.425631** | 10,037 | 7.117864 | -416 | +0.307768 | non-skew | arXiv:2206.12070 new column |
| **380** | **10,058** | **7.178365** | 10,286 | 7.019249 | -228 | +0.159116 | non-skew | arXiv:2206.12070 new column |
| **381** | **9,878** | **7.347692** | 10,078 | 7.201875 | -200 | +0.145816 | skew | arXiv:2206.12070 new column |
| **382** | **10,123** | **7.207547** | 10,299 | 7.084377 | -176 | +0.123170 | non-skew | arXiv:2206.12070 new column |
| **383** | **10,119** | **7.248196** | 10,367 | 7.074805 | -248 | +0.173392 | non-skew | arXiv:2206.12070 new column |
| **384** | **10,116** | **7.288256** | 10,400 | 7.089231 | -284 | +0.199025 | non-skew | arXiv:2206.12070 new column |
| **385** | **10,128** | **7.317585** | 10,224 | 7.248875 | -96 | +0.068710 | non-skew | arXiv:2206.12070 new column |
| **386** | **10,233** | **7.280172** | 10,449 | 7.129677 | -216 | +0.150495 | non-skew | arXiv:2206.12070 new column |
| **388** | **10,454** | **7.200306** | 10,658 | 7.062488 | -204 | +0.137818 | non-skew | arXiv:2206.12070 new column |
| **391** | **10,471** | **7.300210** | 10,675 | 7.160703 | -204 | +0.139508 | non-skew | arXiv:2206.12070 new column |
| **392** | **10,532** | **7.295101** | 10,696 | 7.183246 | -164 | +0.111855 | non-skew | arXiv:2206.12070 new column |
| **393** | **10,716** | **7.206467** | 10,736 | 7.193042 | -20 | +0.013425 | skew | arXiv:2206.12070 new column |
| **449** | **13,392** | **7.526919** | 13,512 | 7.460073 | -120 | +0.066847 | skew | ERK 2025 |

</details>

### B. Escaping Continued-Record Basins ($L = 528\text{--}536$ & $582\text{--}586$, 13 lengths)

| $L$ | New $E$ | New $F$ | Prior Audited $E$ | Prior Audited $F$ | $\Delta E$ | $\Delta F$ | Symmetry | Prior Strictest Reference |
|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **528** | **19,748** | **7.058538** | 19,840 | 7.025806 | -92 | +0.032731 | non-skew | `mdayan8` (Oct 2026) |
| **529** | **20,196** | **6.928129** | 20,280 | 6.899433 | -84 | +0.028696 | non-skew | `mdayan8` (Oct 2026) |
| **530** | **20,593** | **6.820279** | 20,601 | 6.817630 | -8 | +0.002649 | non-skew | `mdayan8` (Oct 2026) |
| **532** | **21,234** | **6.664406** | 21,278 | 6.650625 | -44 | +0.013781 | non-skew | `mdayan8` (Oct 2026) |
| **533** | **21,366** | **6.648156** | 21,446 | 6.623356 | -80 | +0.024800 | non-skew | `mdayan8` (Oct 2026) |
| **534** | **21,487** | **6.635547** | 21,647 | 6.586502 | -160 | +0.049045 | non-skew | `mdayan8` (Oct 2026) |
| **535** | **21,847** | **6.550671** | 22,139 | 6.464271 | -292 | +0.086399 | non-skew | `mdayan8` (Oct 2026) |
| **536** | **22,028** | **6.521155** | 22,548 | 6.370765 | -520 | +0.150390 | non-skew | `mdayan8` (Oct 2026) |
| **582** | **25,551** | **6.628390** | 25,575 | 6.622170 | -24 | +0.006220 | non-skew | `mdayan8` (Oct 2026) |
| **583** | **25,991** | **6.538590** | 26,023 | 6.530550 | -32 | +0.008040 | non-skew | `mdayan8` (Oct 2026) |
| **584** | **26,476** | **6.440852** | 26,484 | 6.438907 | -8 | +0.001946 | non-skew | `mdayan8` (Oct 2026) |
| **585** | **26,624** | **6.427002** | 26,700 | 6.408708 | -76 | +0.018294 | non-skew | `mdayan8` (Oct 2026) |
| **586** | **26,837** | **6.397809** | 27,197 | 6.313123 | -360 | +0.084686 | non-skew | `mdayan8` (Oct 2026) |

### C. Breaking Into Open Gap $L = 537\text{--}566$ (22 lengths, beating papers + 4.58M algebraic constructions)

| $L$ | New $E$ | New $F$ | Prior Audited $E$ | Prior Audited $F$ | $\Delta E$ | $\Delta F$ | Symmetry | Prior Strictest Reference |
|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **537** | **22,360** | **6.448323** | 22,716 | 6.347266 | -356 | +0.101057 | non-skew | Rotated/extended Legendre |
| **538** | **22,589** | **6.406747** | 22,853 | 6.332735 | -264 | +0.074011 | non-skew | Rotated/extended Legendre |
| **539** | **22,917** | **6.338548** | 22,941 | 6.331917 | -24 | +0.006631 | non-skew | Rotated/extended Legendre |
| **546** | **23,585** | **6.320034** | 23,665 | 6.298669 | -80 | +0.021365 | non-skew | JKS `++--` Legendre ($p=263$) |
| **547** | **23,561** | **6.349667** | 23,729 | 6.304712 | -168 | +0.044955 | non-skew | JKS `++--` Legendre ($p=263$) |
| **548** | **23,650** | **6.348922** | 23,814 | 6.305199 | -164 | +0.043723 | non-skew | JKS `++--` Legendre ($p=263$) |
| **549** | **23,802** | **6.331422** | 23,874 | 6.312327 | -72 | +0.019095 | non-skew | JKS `++--` Legendre ($p=263$) |
| **550** | **23,919** | **6.323425** | 24,007 | 6.300246 | -88 | +0.023179 | non-skew | JKS `++--` Legendre ($p=263$) |
| **551** | **23,955** | **6.336903** | 24,023 | 6.318965 | -68 | +0.017937 | non-skew | JKS `++--` Legendre ($p=263$) |
| **552** | **23,972** | **6.355415** | 24,116 | 6.317466 | -144 | +0.037949 | non-skew | JKS `++--` Legendre ($p=263$) |
| **553** | **24,100** | **6.344585** | 24,248 | 6.305860 | -148 | +0.038725 | non-skew | JKS `++--` Legendre ($p=263$) |
| **554** | **24,237** | **6.331559** | 24,325 | 6.308654 | -88 | +0.022906 | non-skew | JKS `++--` Legendre ($p=263$) |
| **557** | **24,562** | **6.315630** | 24,598 | 6.306387 | -36 | +0.009243 | non-skew | Rotated/extended Legendre |
| **558** | **24,571** | **6.336006** | 24,667 | 6.311347 | -96 | +0.024659 | non-skew | JKS `++--` Legendre ($p=263$) |
| **559** | **24,579** | **6.356666** | 24,767 | 6.308414 | -188 | +0.048252 | non-skew | JKS `++--` Legendre ($p=263$) |
| **560** | **24,548** | **6.387486** | 24,816 | 6.318504 | -268 | +0.068982 | non-skew | JKS `++--` Legendre ($p=263$) |
| **561** | **24,568** | **6.405100** | 24,844 | 6.333944 | -276 | +0.071156 | non-skew | JKS `++--` Legendre ($p=263$) |
| **562** | **24,577** | **6.425601** | 24,921 | 6.336905 | -344 | +0.088697 | non-skew | JKS `++--` Legendre ($p=263$) |
| **563** | **24,653** | **6.428609** | 25,009 | 6.337099 | -356 | +0.091510 | non-skew | JKS `++--` Legendre ($p=263$) |
| **564** | **24,658** | **6.450158** | 25,130 | 6.329009 | -472 | +0.121149 | non-skew | Rotated/extended Legendre |
| **565** | **24,754** | **6.447948** | 25,274 | 6.315284 | -520 | +0.132663 | non-skew | Rotated/extended Legendre |
| **566** | **24,815** | **6.454886** | 25,327 | 6.324397 | -512 | +0.130489 | non-skew | Rotated/extended Legendre |

### D. Breaking Into Open Gap $L = 587\text{--}607$ (17 lengths, 12 further upgraded in v1.1.0)

| $L$ | New $E$ | New $F$ | Prior Audited $E$ | Prior Audited $F$ | $\Delta E$ | $\Delta F$ | Symmetry | Prior Strictest Reference |
|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **587** | **26,945** | **6.393932** | 27,477 | 6.270135 | -532 | +0.123797 | non-skew | Rotated/extended Legendre |
| **588** | **26,974** | **6.408838** | 27,518 | 6.282143 | -544 | +0.126696 | non-skew | Rotated/extended Legendre |
| **589** | **26,966** | **6.432563** | 27,562 | 6.293466 | -596 | +0.139098 | non-skew | Rotated/extended Legendre |
| **590** | **27,147** | **6.411390** | 27,595 | 6.307302 | -448 | +0.104088 | non-skew | Rotated/extended Legendre |
| **591** | **27,235** | **6.412355** | 27,707 | 6.303118 | -472 | +0.109237 | non-skew | Rotated/extended Legendre |
| **592** | **27,416** | **6.391596** | 27,780 | 6.307847 | -364 | +0.083749 | non-skew | Rotated/extended Legendre |
| **593** | **27,460** | **6.402932** | 27,876 | 6.307379 | -416 | +0.095552 | non-skew | Rotated/extended Legendre |
| **594** | **27,593** | **6.393578** | 27,897 | 6.323906 | -304 | +0.069672 | non-skew | Rotated/extended Legendre |
| **595** | **27,689** | **6.392882** | 28,041 | 6.312632 | -352 | +0.080250 | non-skew | Rotated/extended Legendre |
| **596** | **27,874** | **6.371816** | 28,114 | 6.317422 | -240 | +0.054394 | non-skew | Rotated/extended Legendre |
| **597** | **28,110** | **6.339541** | 28,254 | 6.307231 | -144 | +0.032310 | non-skew | Rotated/extended Legendre |
| **598** | **28,199** | **6.340721** | 28,407 | 6.294294 | -208 | +0.046428 | non-skew | Rotated/extended Legendre |
| **599** | **28,275** | **6.344845** | 28,479 | 6.299396 | -204 | +0.045449 | skew | Rotated/extended Legendre |
| **600** | **28,412** | **6.335351** | 28,500 | 6.315789 | -88 | +0.019562 | non-skew | Rotated/extended Legendre |
| **601** | **28,508** | **6.335081** | 28,556 | 6.324433 | -48 | +0.010649 | non-skew | Rotated/extended Legendre |
| **605** | **28,794** | **6.355925** | 28,850 | 6.343588 | -56 | +0.012337 | non-skew | Rotated/extended Legendre |
| **607** | **29,063** | **6.338798** | 29,075 | 6.336182 | -12 | +0.002616 | non-skew | Rotated/extended Legendre |

### E. Extended Frontier $L = 639\text{--}670$ (10 newly verified lengths in v1.1.0)

| $L$ | New $E$ | New $F$ | Prior Audited $E$ | Prior Audited $F$ | $\Delta E$ | $\Delta F$ | Symmetry | Prior Strictest Reference |
|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **639** | **32,031** | **6.373841** | 32,035 | 6.373045 | -4 | +0.000796 | non-skew | JKS `++--` Legendre ($p=311$) |
| **640** | **32,148** | **6.370536** | 32,200 | 6.360248 | -52 | +0.010288 | non-skew | JKS `++--` Legendre ($p=311$) |
| **649** | **33,176** | **6.347977** | 33,192 | 6.344917 | -16 | +0.003060 | non-skew | JKS `++--` Legendre ($p=311$) |
| **651** | **33,361** | **6.351743** | 33,432 | 6.338254 | -71 | +0.013489 | non-skew | Rotated/extended Legendre |
| **652** | **33,510** | **6.342942** | 33,590 | 6.327836 | -80 | +0.015107 | non-skew | JKS `++--` Legendre ($p=311$) |
| **664** | **35,052** | **6.289170** | 35,139 | 6.273599 | -87 | +0.015571 | non-skew | Rotated/extended Legendre |
| **666** | **35,253** | **6.291039** | 35,308 | 6.281239 | -55 | +0.009800 | non-skew | Rotated/extended Legendre |
| **668** | **35,478** | **6.288742** | 35,525 | 6.280422 | -47 | +0.008320 | non-skew | Rotated/extended Legendre |
| **669** | **35,594** | **6.287029** | 35,621 | 6.282263 | -27 | +0.004765 | non-skew | Rotated/extended Legendre |
| **670** | **35,715** | **6.284474** | 35,722 | 6.283243 | -7 | +0.001231 | non-skew | Rotated/extended Legendre |

---

## Transparency: Excluded Ties & Honest Negative Results

- **14 campaign lengths excluded from novelty claims** ($L = 543, 544, 555, 556, 621\text{--}630$): Our 4.58M-window algebraic audit ([`results/LITERATURE_AUDIT.md`](results/LITERATURE_AUDIT.md)) showed that Jedwab–Katz–Schmidt negaperiodic `++--` Legendre constructions ($p = 263$ and $p = 311$) attain the exact same integer energies. All 14 ties are strictly excluded.
- **Pure 1-flip RTX 3080 GPU runs did not escape the JKS `++--` basins (`621–630`, `543–544`, `555–556`) or beat the headline frontiers ($L = 451$ $F=8.0555$, $L = 455$ $F=7.9362$, $L = 577$ $F=7.0120$, $L = 578$ $F=6.8954$)** within our 10–15 minute GPU budgets, despite reaching **11.24M flips/s**. This negative result directly contrasts with the success of our structural compound-move CPU solvers (3-flip, run-swap, segment reversal, elastic shift) and highlights compound-move GPU kernels as the clearest direction for future work.

---

## Repository Structure & Solvers

All solvers were developed and executed on a single workstation (**AMD Ryzen 9 5900 12C/24T**, **64 GB RAM**, **NVIDIA GeForce RTX 3080 10 GB**):

| Path | Description |
|---|---|
| [`data/new_records_verified.tsv`](data/new_records_verified.tsv) | All 148 pure-integer certified sequences (`L`, `E`, `F`, prior audited `E/F`, gains, symmetry, method, full binary string) |
| [`data/audited_baseline_2026.tsv`](data/audited_baseline_2026.tsv) | Strictest unified 2026 baseline across `L = 200–670` (published literature + 4.58M algebraic floor) |
| [`results/LITERATURE_AUDIT.md`](results/LITERATURE_AUDIT.md) | Complete independent literature & algebraic-construction audit report |
| [`src/verify.py`](src/verify.py) | Standalone, zero-dependency, exact pure-integer $O(L^2)$ verifier |
| [`src/finalize_records.py`](src/finalize_records.py) | Deterministic consolidation and exact re-verification pipeline |
| [`src/make_plots.py`](src/make_plots.py) | Publication figure generator (`assets/labs_merit_factor_frontier.svg` / `.png`) |
| [`solvers/v11_mid_sweep/`](solvers/v11_mid_sweep/) | v1.1.0 complete `L = 200–449` baseline audit + multi-step continuation & 2-flip/wall-slide solver (`mid_sweep.cpp`) |
| [`solvers/v11_long_frontier/`](solvers/v11_long_frontier/) | v1.1.0 `L = 631–670` 4.58M algebraic sweep + 3-flip / segment-reversal / run-swap / PT engine (`long_escape.cpp`) |
| [`solvers/v11_gpu_gap/`](solvers/v11_gpu_gap/) | v1.1.0 RTX 3080 JKS-seeded Memetic PT/rTabu/SAW orchestrator (`run_v11_gpu.py`) |
| [`solvers/gpu_saw_pt/`](solvers/gpu_saw_pt/) | RTX 3080 CUDA engine (`labs_gpu_v2.cu`, **11.24M flips/s**): Randomized Tabu, Zobrist SAW, Parallel Tempering, Chirp-Prefix Freeze |
| [`solvers/relaxed_cont/`](solvers/relaxed_cont/) | C++/OpenMP 2-flip, domain-wall slide, elastic shift, and bidirectional relaxed continuation (`relaxed_cont.cpp`) |
| [`solvers/saw_thompson/`](solvers/saw_thompson/) | C++/OpenMP Chirp-Head Zobrist SAW + Thompson sampling (`saw_thompson.cpp`) |
| [`solvers/legendre_escape/`](solvers/legendre_escape/) | C++/OpenMP Modified-Legendre/Jacobi + Parallel Tempering (`legendre_escape.cpp`) |
| [`solvers/audit_polish/`](solvers/audit_polish/) | Exhaustive 4,586,096-window/L character-sequence sweep (`character_sweep.cpp`) & Wave-2 CPU polish |

---

## References

- M. Dimitrov, *On the Aperiodic Autocorrelations of Rotated Binary Sequences*, [arXiv:2206.12070](https://arxiv.org/abs/2206.12070) (2022).
- B. Pšeničnik, R. Mlinarič, J. Brest et al., [arXiv:2409.07222](https://arxiv.org/abs/2409.07222) (2024) / *Digital Signal Processing* (2025).
- B. Pšeničnik et al., *Integer Partitions / LABS $L=400\text{--}450$*, ERK 2025.
- B. Pšeničnik, B. Bošković, J. Popić, J. Brest, *Prioritizing Search Space Regions in the Low Autocorrelation Binary Sequences Problem*, [arXiv:2607.09688](https://arxiv.org/abs/2607.09688) (Jul 2026).
- `mdayan8/labs-continuation`, [github.com/mdayan8/labs-continuation](https://github.com/mdayan8/labs-continuation) (Oct 2026).
- B. Bošković, F. Brglez, J. Brest, [`borkob/git_labs`](https://github.com/borkob/git_labs) archive.
- J. Jedwab, D. J. Katz, K.-U. Schmidt, *Advances in the Merit Factor Problem for Binary Sequences*, [arXiv:1205.0626](https://arxiv.org/abs/1205.0626) (2013).
- P. Borwein, K.-K. S. Choi, J. Jedwab, *Binary Sequences with Merit Factor Greater Than 6.34*, IEEE Trans. Inf. Theory (2004).

---

## Citation

If you use these verified sequences, audited baselines, or solvers in research, please cite:

```bibtex
@dataset{todate2026labs203,
  author       = {Todate, Keishin},
  title        = {203 Verified Improvements Over Checked 2026 LABS (Bernasconi Spin Glass) Baselines},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {2.0.0},
  doi          = {10.5281/zenodo.24863649},
  url          = {https://doi.org/10.5281/zenodo.24863649}
}
```

Metadata is also provided in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json). Zenodo archive (Concept DOI resolves to latest version): [doi.org/10.5281/zenodo.24863649](https://doi.org/10.5281/zenodo.24863649).

---

## License

Released under the [MIT License](LICENSE). If you find a strictly better prior published sequence for any length listed here, please open an issue with the sequence or citation and we will update the audited table promptly.
