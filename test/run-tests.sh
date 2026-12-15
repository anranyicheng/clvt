#!/usr/bin/env bash
# ============================================================
# run-tests.sh — clvt 自动化测试运行器（唯一入口）
# 用法: bash test/run-tests.sh [选项]
#   无参数: 运行所有默认套件（跳过性能基准）
#   --suite NAME: 只运行指定测试套件
#   --list: 列出所有可用测试套件
#   --all: 连性能基准一起运行
#
# 说明: test/ 下每个测试套件都在本脚本登记（SUITES + DEFAULT_ORDER/
#       BENCH_SUITES）。启动时自检运行列表覆盖全部已注册套件，任何
#       「新增了测试文件却忘记接线」都会直接报错退出。
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SBCL="${SBCL:-sbcl}"
TIMEOUT="${TIMEOUT:-300}"
# SBCL 动态空间大小（MB）。冷编译整个库（新克隆目录首次运行、CI 干净容器）
# 在 SBCL 默认动态空间下可能直接 "Heap exhausted, game over" 崩溃，进程带着
# 空输出退出 —— 运行器只能报一句无法追查的 "?/?"。统一给足内存。
SBCL_DYNAMIC_SPACE_SIZE="${SBCL_DYNAMIC_SPACE_SIZE:-4096}"

# 颜色
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

# 测试套件定义
declare -A SUITES
SUITES[run_all_tests]="143 基础函数测试"
SUITES[run_param_tests]="155 3D+ 参数化测试"
SUITES[nested-test]="60 AI/ML 函数组合测试"
SUITES[robustness-test]="178 鲁棒性边界测试"
SUITES[coverage-gap-test]="97 numpy/pytorch 覆盖差距测试"
SUITES[comprehensive-test]="119 综合功能测试"
SUITES[auto-compare-test]="63 JSON 自动对比测试"
SUITES[legacy-coverage-test]="284 静态JSON时代未接线用例盘活 (gen_all/gen_param 遗产 281 例 + narrow 语义回归 3 例)"
SUITES[benchmark-copy]="性能基准测试"
SUITES[numpy-compare-test]="69 numpy/pytorch 实时对比测试"
SUITES[extensions2-test]="37 新增函数测试 (fliplr/geomspace/one-hot/layer-norm等)"
SUITES[nan-random-test]="89 NaN 随机数测试"
SUITES[property-test]="性质测试"
SUITES[test-extensions]="19 扩展函数回归测试"
SUITES[simd-test]="SIMD 路径测试"
SUITES[perf-fastpath-test]="16 非复数快路径护栏 (GEMM 分块/归约行累加/窄整型/astype/连续化/AVX-512 内核接管的选路结构与机器无关倍率；纯正确性测试抓不到「选路退化」)"
SUITES[test-overlap]="6 重叠拷贝回归测试"
SUITES[svd-fast-path-test]="SVD 双路径测试 (差分参考/选路不变量/数学性质/numpy对比/退化形状)"
SUITES[linalg-fast-path-test]="LINALG 双路径测试 (lu/qr/solve/chol/eig: 差分参考/选路不变量/数学性质/numpy对比/边界)"
SUITES[test-copy-into]="41 vt-copy-into 正确性测试 + 复数×非连续 typed-walk (转置/翻转/3-D 置换/非连续 dest 与独立参照逐位相等 + c128T 拷贝 ≤8× 实数线护栏)"
SUITES[bool-dtype-test]="327 布尔 dtype 测试 (52 例 numpy 逐例对照: 内容测试/比较/逻辑/any-all(轴·keepdims·空·NaN)/isclose·array_equal·allclose/isin·in1d/astype 真值化/sum 升 int64 + dtype 契约·0/1 不变量·打印·npy |b1 往返 + 布尔算术语义 + 逻辑视图/物理视图分层与四个内部解包点 + vt-ref 布尔化·setf·vt-view bool→uint8|int8·from-sequence 的 T/NIL 叶子与 0 维标量·flatten :bool·vt-put 布尔标量)"
SUITES[io-interop-test]="77 vt-load/vt-save 持久化与 numpy .npy 互操作测试（含 NaN payload 逐位/视图字节等价/不变性/覆盖语义）"
SUITES[io-exec-test]="可执行层序列化测试 (npy 整块拷贝与逐元素路径逐字节对拍 × 11 dtype × 5 形状 + lisp 流式写与旧 prin1 逐字符相同 + 往返语义 + 倍率护栏)"
SUITES[test-simd-batch-matmul]="5 SIMD 批量矩阵乘测试"
SUITES[gemm-avx512-test]="49 AVX-512 f64 GEMM 机器码内核测试 (EVEX 发射器/掩码尾块/写边界哨兵/非对齐 SAP; 与 sb-simd 内核逐位对照, n%4 的尾部标量列按 §7.3 放宽为 ≤1e-15 且必须只落在这些列)"
SUITES[test-bug0]="37 已知 bug 回归测试"
SUITES[test-ai-edge-cases]="40 AI 主流函数语义回归测试 (matmul 1-D/广播 0-size/BCE NaN/vstack)"
SUITES[memsafety-tests]="6 :out 快路径内存安全测试"
SUITES[out-contig-tests]="23 out 连续/非连续写入测试"
SUITES[shape-degenerate-tests]="70 空形状/退化形状表驱动测试 (C1/C2 类目, 见 TEST-PLAN.md)"
SUITES[property-strided-tests]="67 选路不变量/代数恒等式测试 (C8 类目, strided≡contiguous)"
SUITES[error-contract-tests]="19 错误路径契约测试 (C7 类目, L2 底线)"
SUITES[refactor-bugfix-tests]="55 v0.3.5 重构回归测试 (floor族NaN/insert numpy语义/solve校验/tensordot负轴等)"
SUITES[contract-regression-test]="202 numpy/pytorch 契约对齐回归 (广播写穿拦截/roll拷贝语义/diagonal轴参数/均分整除/where单参形态/标量choice/浮点索引报错但空索引合法/digitize形状·bins/insert moveaxis/本轮视图写入·select default·bincount·digitize NaN·unique切片·nextafter·along-axis·list入口修复；期望来自 numpy 实测)"
SUITES[numpy-convention-tests]="63 numpy 对齐语义测试 (空归约/:out解耦/mod零除/true_divide/random校验/clip·where 签名)"
SUITES[out-contract-v2-test]="56 :out 契约 v2 严格相等测试 (形状/dtype/可写/别名/非连续 out)"
SUITES[nan-broadcast-test]="31 NaN/Inf 广播对齐 numpy 测试 (算术/极值/比较/归约/dtype 提升)"
SUITES[uncovered-coverage-test]="136 覆盖缺口测试 (此前无任何测试/example 调用的公开函数 + identity/vander/atanh 回归)"
SUITES[extensions3-test]="261 补充 NumPy 缺失函数测试 + 审查修复回归 (extensions3 + 审查报告 P0/P1/P2 + R-3 整数提升回归)"
SUITES[extensions-opt-test]="283 六个扩展函数的优化回归 (flatnonzero/ravel-multi-index/tril·triu-indices/vander/resize/indices: 与**独立重写**的朴素参照逐位对拍 shape·dtype·每元素(窄整型补码回绕/NaN 计入非零/偏移与步长视图/空与 0 维/:bool 与复数) + 机器无关倍率护栏(优化版 ÷ 逐元素旧算法: ravel-multi-index 527×·triu 317×·tril 307×·vander 183×·indices 68×·resize 55×·flatnonzero 6.5×); 首轮即抓出 vt-indices 复数兜底分支的越界写法与 :bool 的 TYPE-ERROR)"
SUITES[fastmap-invariant-test]="24 数学函数快路径不变量测试 (宏展开结构 + 计时上界, 防 vt-fast-map→vt-map 性能回归)"
SUITES[perf-simd-ew-test]="234 逐元素 SIMD 快路径测试 (二元/一元内核与标量内联逐位对拍·:bool 真值化·融合算子≡分步·行/列广播选路结构 + 倍率护栏)"
SUITES[perf-reduce-pow-test]="54 标量幂专用循环与归约内核测试 (pow≡逐元素 expt 逐位·接管判据 9 条·归约与朴素顺序参考逐位·NaN 跳过/传播·窄整型/布尔·倍率与绝对时间护栏)"
SUITES[strided-ew-simd-test]="143 非连续逐元素遍历与 run 级 SIMD 测试 (10 种视图形态(行/列切片·转置·翻转负步长·3D·rank0·零长度)× 4 算子 × 3 dtype 与闭包参考逐位·广播轴·±0/NaN载荷/Inf·钩子判据 4 条·开关逐位一致·非连续 :out·倍率护栏)"
SUITES[complex-linalg-test]="216 复数线性代数测试 (46 项 numpy 2.4.6 差分对照: det/inv/solve/cholesky/QR/SVD/厄米特特征值/pinv/lstsq/rank/cond/matrix-power/einsum + 重构&正交&酉恒等式 + MP 四条条件 + 随机/退化/SPD/lstsq 数值压测(108 条, σ²=eig(A^H A) 交叉验证) + :out 与奇异/非正定报错契约 + 实数回归网; 期望由 test/gen_complex_linalg_expected.py 生成)"
SUITES[setops-axis-trace-test]="56 按轴去重/迹 测试 (37 项 numpy 2.4.6 差分对照: vt-unique :axis 含 return-index/inverse/counts、NaN 行不折叠、非连续视图、退化形状 + vt-trace :offset/:axis1/:axis2 含高维收缩 + 契约断言 + 实数回归网; 期望由 test/gen_setops_axis_expected.py 生成)"
SUITES[einsum-gemm-layout-test]="36 einsum GEMM 布局归一化 (§16.26: NN/NT/C-转置/兜底 四条路径各档尺寸 + 批量含广播与批量NT + f32/i32/i64/c128/c64 + 转置输入/切片/非连续 :out/小矩阵 + SIMD关与单线程不变; 主断言 = 与 vt-matmul 逐位相等)"
SUITES[astype-cast-test]="663 vt-astype 转换矩阵与复数快路径测试 (100 格 10dtype×10dtype numpy 2.4.6 差分对照 + 契约断言(取实部/虚部补0/NaN·Inf→整数=0/符号零/rank-0/空张量/广播视图) + 转置·翻转·切片·广播视图与连续副本等价 + 性能护栏(复数转换 ≤8~10× 实数线, 优化前 17~41ms→1~4ms); 期望由 test/gen_astype_cast_expected.py 生成)"
SUITES[order-stat-test]="266 顺序统计量正确性与退化护栏 (median/percentile/nanmedian 与「排序+位置公式」独立参照逐点一致(6 种分布×7 种规模×5 个分位点) + 重复值密集/已排序/逆序相对随机输入的倍率护栏；修复前后：全零 200k 10.7s→1ms、降序 400k 142ms→21ms)"
SUITES[cx-extreme-argsort-test]="74 复数极值族与 argsort/topk 的正确性 + 倍率护栏 (maximum/minimum/fmax/fmin 与字典序独立参照逐点一致(16x16 值对 x 2 dtype), clip=min(max), 4 种布局(连续/广播/转置/步进)同语义, argsort 双射+非降序+稳定性+多轴, topk 与排序切片一致且下标回指; 修复前 1M: maximum 804ms→7ms, clip 1600→9ms, argsort 2115→283ms, topk 490→303ms);"
SUITES[nan-fused-test]="302 nan 族 / var / nan_to_num 的单趟内核 (与「掩码+单位元替换+既有归约」的流水线逐例对拍: nansum/nanmean/nanmax/nanmin/nanvar/nanstd x c128/c64 x 11 种输入(含 a[0] 是 NaN、全 NaN、空、单元素、±Inf) x ddof 0/1/2 + 0 维 + vt-var/vt-std 实数与复数 + nan_to_num 四 dtype 逐位比较(含 :out 与整数输入) + 复数一元算子遇 NaN 不抛条件; 1M 实测: nanmean c128 19.9->1.3ms, nanvar 49.8->3.0, nanmax 22.4->1.8, nansum 7.0->1.3, nan-to-num 78.9->5.5, var c128 27.2->1.2, var f64 6.5->1.1, nansum f64 8.9->0.8)"
SUITES[predicate-mask-perf-test]="290 谓词族 / 掩码 / 索引收集的执行层重写回归 (谓词族 positive-p/negative-p/zero-p/nonzero-p/even-p/odd-p、isposinf/isneginf/signbit、astype→:bool 的真值化、choose、corrcoef、nonzero/argwhere/flatnonzero/extract 族、trim-zeros: 与**独立重写的按定义朴素参照**逐位对拍 shape·dtype·每元素(±0.0 符号位/NaN 计入非零/负 NaN 的符号位/复数的任一分量/转置·步长·偏移·翻转视图/空与 0 维/广播与越界裁剪) + 12 条机器无关倍率护栏(旧算法逐字复刻 vs 优化版: positive-p 15×·nonzero-p 15×·bool 输入 6.5×·signbit 16×·astype→bool 13×·argwhere 4.5×·nonzero 13×·choose 48×·corrcoef 3.9×·trim-zeros 旧实现把 1M 摊平成 list 故差距极大); 1M 实测: positive-p 29->2.0ms、zero-p 32->2.1、nonzero-p 31->1.7、even-p 65->15、signbit 31->1.7、astype→bool f64 19.5->1.5、argwhere 17.5->3.4、nonzero 39->3.2、choose 264->5.6、corrcoef 148->38、trim-zeros 235->0.0003；外加 +vt-mask-in-types+ 增 (unsigned-byte 8) 一格后 :bool 输入不再走逐元素泛型路径)"
SUITES[selection-test]="2170 顺序统计量的算法 (median/nanmedian 与 numpy 2.4.6 逐例对拍(1/2/3 维 x axis/keepdims，输入由整数取模公式生成、两边逐位相同) + topk 与 argsort 路径**逐位一致**(6 dtype x 并列/NaN x 1/2/3 维 x sorted=nil x 非连续) + 全 NaN/单分量 NaN 语义 + 倍率护栏; 1M: median c128 225->30ms, median c64 205->26, median c128 axis0 152->37, nanmedian c128 216->30, topk f64 k=10 174->2.2, topk c128 k=10 297->3.0)"
SUITES[complex-elementary-test]="181 复数初等/三角/反三角/反双曲函数 (441 点网格(21 实部x21 虚部, 含 ±0/±Inf/NaN/±1d300) x log/log2/log10/sign/sinc/tan/tanh/asin/acos/asinh/acosh/atanh 与 numpy 2.4.6 逐点对拍 + 分支切割/极点/NaN 组合的显式断言(log(-0±0i)=-Inf±πi、atanh(±1±0i)=±Inf±0i、asin 对 NaN 虚部不再抛类型错误) + dtype/shape/:out/:base/空数组契约 + 4 个前移内核(sign/sinc/expm1/log1p)的标量参考回归 + 9 条**倍率**护栏(3 条 c128/f64 + 6 条 相对 vt-exp 锚点; 无绝对毫秒断言, 见 CONVENTIONS §16.16 第 7 条); 1M complex128 累计: log 352->45ms, sign 104->16, tan 203->83, tanh 192->46, asin 915->127, acos 876->99, asinh 949->79, acosh 866->96, atanh 75->55; 441 点不一致 499->0)"
SUITES[cx-reduce-where-test]="119 极值归约与掩码三元选择的正确性 + 倍率护栏 (vt-where 与逐元素参考一致(8 实数 dtype + 2 复数 dtype x 4 种掩码) + 广播/转置视图/:out 复用/参数配对; amax/amin 的 NaN 传播、单轴、c64/c128、空归约报错; 排序双缓冲乒乓的 1..1000 规模边界; 倍率护栏 where<=4x / amax<=8x; 修复前 1M: amax 41ms->3ms, where 32->5ms, nansum 35->5ms, nanvar 65->28ms)"
SUITES[complex-ops-test]="128 复数数据搬运层测试 (97 项 numpy 2.4.6 差分对照: 转换/拼接/剪切/集合/nan 族/缩并/卷积 + dtype&shape 契约 + :out 硬契约 + 未支持组合报错 + 实数回归网; 期望由 test/gen_complex_ops_expected.py 生成)"
SUITES[complex-dispatch-test]="17 复数分派结构回归（第十二/十三轮 §16.32: 159 个已迁移符号必须是具名 DEFUN 而非 setf 装的匿名包装（重载安全的充分必要条件）· list 入参走复数路径 · 拒绝型守卫 · 实数路径不回归 · 复数语义抽样 · :out 契约）"
SUITES[complex-reload-test]="14 重载单文件不丢复数（第十三轮 S7 验收核心: 逐一重载 dispatch/complex-kernels/manip/elementwise/reduce-stats/setops/linalg/extensions/extensions3/complex/complex-ops/complex-linalg 共 12 个源文件，每轮 19 个探针覆盖全部 159 个迁移符号的代表语义必须不变 —— 覆盖式架构下这一条必然失败）"
SUITES[dtype-weak-scalar-test]="14 弱标量提升回归（第十一轮 §16.31: Lisp 标量按 numpy NEP 50 只贡献种类不贡献宽度 —— f32/c64/i32/i8/u8 的「+标量」不再静默升宽; 覆盖 vt-+ / vt-/ / vt-pow / vt-maximum 与值正确性）"
SUITES[complex-nan-inf-test]="77 复数 NaN/Inf 与 median 契约（第十轮 §16.30: median 在 axis=nil/空 fiber/NaN 传播三处与实数路径分叉 · 前缀扫描首元素直拷（-0.0 符号位、Inf 元素）· nan* 家族含 ±Inf 与全 NaN 切片 · isnan/isinf/isfinite/nan_to_num/含 NaN 排序 · axis 元组归约 · :out 非连续/转置/原地 · einsum 九种模式）"
SUITES[complex-scan-axis-test]="26 复数沿轴扫描回归（第九轮 §16.29: cumsum/cumprod/nancumsum/nancumprod 在 axis<rank-1 时只算第一条 fiber 的静默错值 · 2D 两轴 + 3D 三轴 + 负轴 + 转置视图 + c64 + 退化/空轴 + :out 连续与非连续 · 期望值取自 numpy 2.3.5 逐位相等 · 实数路径回归）"
SUITES[complex-gap-test]="50 复数缺口回归（第八轮 §16.28: from-array/from-sequence/full 的 dtype 推断保住虚部 · float_power 复数主值分支与 NaN 边界 · cbrt 对齐 numpy 的确定性拒绝 · layer-norm 复数分支（复数均值+实数方差）· 已支持函数抽查）"
SUITES[scan-first-element-test]="38 累积扫描首元素语义（第十四轮 §16.30.3: numpy 的 accumulate 首个输出是输入本身而非 OP(单位元,输入) —— cumsum([-0.0]) 的符号位、cumprod 的 inf*0、nan 族掩码后的首元素；覆盖实数线三条路径(快路径/axis/展平) + 复数回归 + dtype 提升 + :out 非连续落点。测试进程故意不屏蔽浮点陷阱）"
SUITES[cumulative-axis-test]="70 累积沿轴 + nanmedian 多轴（第十五轮 §16.35: 沿轴累积从 196ms 降到 4ms 的**逐位回归** —— 用独立朴素参照(list+坐标换算，不碰 strides)对照 2D/3D/负轴/步长切片/转置/负步长/4 dtype/int8 提升/空轴/轴长1/:out 列视图与完全别名 + 性能护栏(沿轴 ≤40× 展平) · nanmedian axis 列表(含 keepdims/负轴/顺序无关/NaN/复数字典序/连续与非连续 :out/重复轴与越界报错)，期望值 numpy 2.4.6 实测）"
SUITES[reduce-shape-axis-test]="145 归约/求解的「形状 × 轴 × 序列参数」契约回归（差分模糊测试挖出的九类真实缺陷: vt-solve/vt-inv 的结果秩只由输入秩决定（b 为 (n,1) 不再被压成 (n)、1×1 不再返回 shape (1)）· vt-ptp 全归约返回 0 维 vt 且支持 :keepdims · vt-nanmedian 全局 keepdims 返回全 1 形状 · vt-median 的多轴/单元素列表/负轴/顺序无关（含复数字典序与非连续视图）· vt-percentile/vt-quantile 的多轴 × 分位点序列 × keepdims 组合 · vt-left/right-shift 的第二操作数为张量（含广播与 NEP 50 dtype 规则）· vt-histogram 的 :bins 边界序列（左闭右开/区间外丢弃/NaN 不入箱/density）· 复数守卫去重后 nn 与统计函数仍按契约拒绝 · 多轴归约族的形状一致性交叉网；期望值 numpy 2.4.6 实测）"
SUITES[degenerate-empty-test]="331 「退化形状 / 空张量 / 角参数」契约回归（换轴：把维度推到边界——shape 含 0、0 维、单观测、num=0、分母为 0。十组真实缺陷: cumsum/cumprod 沿轴 × 元素数 0 的 aref 越界（快路径里程计与通用 fallback 两处，nancumsum/nancumprod 第三个内核同病）· vt-indices 深层维度含 0 时 stride 被兜成 1 后越界写 · vsplit/hsplit/dsplit 把轴长 0 判成「不整除」 · vt-cov/vt-corrcoef 零观测未屏蔽浮点陷阱、角分母被换成 n_obs（cov([5.]) 应 nan）、corrcoef 标量分支硬编码 1.0（应 C/sqrt(C²)）· linspace/logspace/geomspace 的 num=0 报错（numpy 返回空，且 geomspace 的零校验先于 num）· vt-bincount 缺 :weights（结果恒 float64、负权重合法、复数权重按 numpy 拒绝）· vt-random-choice 的 :p 不接受张量（numpy 的 p 就是 ndarray）· 随机族裸 assert 改带函数名的消息 · IO 往返位模式保真（空/0 维/非连续/NaN/±0/复数，188 组合零失败的固化）· dtype 转换矩阵抽样（11×11 全组合 121 条差分零失败的固化）；期望值 numpy 2.4.6 实测）"
SUITES[empty-axis-binning-test]="255 长度为 0 的轴 / −0.0 / 先算摘要再判断 契约回归（(1- dim) 在 dim=0 处是 −1 而 offset 是 (unsigned-byte 44)：vt-flip 全轴与单轴、vt-slice 负步长在空轴上把 offset 推负，崩在下一次 %make-vt 的类型检查上（numpy 的 data 指针不动）；vt-histogram 空输入不再泄漏 vt-AMIN 内部错误、全等值的 ±0.5 由单精度字面量改 double（1e8/1e10/1e15 边界逐位对齐、1e18 与 numpy 一样拒绝）；%carg 用 zerop 判零丢掉 −0.0 的符号位（angle(−0.0+0.0i) 应 π）；整型/浮点输入必须给同一组边界；:weights（整型/布尔→int64、浮点→float64、形状校验、复数拒绝）与 density（总计 0→NaN、逐箱宽度归一）；复数 correlate/convolve 的空序列校验原先只写在实数分支；期望值 numpy 2.4.6 实测，CONVENTIONS §17.10.23）"
SUITES[nn-core-sweep-test]="610 AI 计算核心算子的正确性大扫描 —— 逐元素/线代/卷积/归约/搬运/gather/类型/激活，
以及多层组合（softmax = exp→sum→div、layernorm = reduce→rsqrt→affine、attention = matmul→scale→softmax→matmul、
MLP 层 = matmul→bias→activation、残差 = add∘f）。同一张用例表在 Lisp 与 numpy 2.4.6 两侧各跑一遍（347 条，
逐位/ULP 比对），这里收录元素数 ≤ 32 的 201 条作为不需要 numpy 的常驻回归；本轮由它撞出 vt-hypot 混型降精度
（f64+f32 → f32）、vt-convolve 静默展平多维输入、:uint32/:uint64 的 ECASE 泄漏三组缺陷，CONVENTIONS §17.10.24）"
SUITES[complex-matmul-perf-test]="53 复数 matmul 内核回归 (正确性: 朴素三重循环逐位对照/尾路径 n%4/退化与零尺寸/切片视图 offset/批量与 batch 广播/einsum NN·NT·转置输出逐位一致/c64·c128/:out; 性能护栏: 新内核 ≥1.3× 旧形状、≤3.5× 实数标量行内核、并行不改结果; 见 CONVENTIONS §16.27)"
SUITES[reduce-global-narrow-perf-test]="697 窄整型全归约「塌轴」路径回归 (值 ≡ 朴素参照: 5 窄 dtype(bool/int8/uint8/int16/uint16) × 3 形状 × 7 算子(sum/prod/max/min/all/any/count-nonzero) 含 int64 补码回绕的 prod 溢出; 物理形态无关性: 6 种视图(转置/翻转/双负步长/reshape+转置/3D 置换) 逐位相同; dtype 契约: sum/prod→int64、max/min→输入、all/any→:bool; 退化(空/单元素/0 维)单位元与报错; 4 条机器无关倍率护栏: 秩不变性 2D/1D 与 3D/1D、窄整型÷int32、全局÷沿轴、amax÷sum; 1M 实测 all(bool) 2D 9.12→0.54ms(17×)、sum(int8) 2D 9.23→0.42ms(22×), 见 CONVENTIONS §7.4.6)"
SUITES[search-act-perf-test]="搜箱/取整/激活 三组执行层改写回归 (digitize: 比较域特化 double/s64 两内核, 新实现 ≡ 逐字复刻的泛型二分实现 逐位对拍, 覆盖 8 种 x dtype × bins 递增·递减 × side 左右 × 6 种物理形态 + 空/单bin/0维/非单调报错/lists bins; floor·ceiling: 走 ffloor·fceiling, 与改前 %floor-family-body1 展开逐位对拍, 覆盖 ±0.0/denormal/2^53±1/1e300/NaN/±Inf 且钉住 floor(-0.0)=-0.0 与 numpy 对齐, 反向断言 round·truncate 未被波及; swish·leaky-relu·hard-sigmoid: 与逐字复刻的改动前实现逐位对拍(f64/f32/整数/边界值/转置·翻转/:out/0维/空/多 alpha); 8 条机器无关倍率护栏; 1M 实测 digitize 161.3→16.7ms(9.7×)、swish 24.2→12.1、leaky-relu 16.1→6.4、hard-sigmoid 10.9→8.2、floor 4.12→3.11、ceiling 4.13→2.98, 见 CONVENTIONS §7.4.8)"
SUITES[scatter-quantile-cum-test]="168 分散写/分位/NaN 累积 三组执行层改写回归 (put: 新内核 ≡ 逐字复刻的改动前通用路径 逐位对拍, 覆盖 9 种目标 dtype × 4 种下标 dtype × 3 种 mode(raise/clip/wrap) × 连续·转置·翻转·带偏移切片 × 标量/T/NIL/列表循环/张量循环 × 空下标·0维下标·标量下标, 并按底层基数组比对; percentile·quantile: 与改动前「两次独立 select」的内核逐位对拍, 覆盖 5 种 interpolation × q=0..1 含端点/1-1/3 · 含 NaN · 5 种输入 dtype · 沿轴逐行逐列 · keepdims · 分位序列; %e3-quantile-buffer(nan 分位内核) 与「三次 select」旧写法对拍 20 组随机缓冲; nanpercentile 插不插 NaN 结果相同; nancumsum·nancumprod: 与按定义手写的参考实现逐位对拍(首元素 NaN/-0.0 掩码、5 种输入 dtype、沿轴、:dtype 目标含 bool 真值化、连续与非连续 :out、空输入); 7 条机器无关倍率护栏; 1M 实测 put 238→2.3ms(103×)、percentile(25) 145→16.5ms(8.8×)、quantile[.25 .75] 291→32.4ms(9×)、nancumsum 13.9→3.6ms(3.9×), 见 CONVENTIONS §7.4.11)"
SUITES[put-sort-scale-test]="276 下标批量写回线性化 + 归并乒乓回归 (%VT-CAST-RAW 与 VT-CAST 全值域(36 值 × 11 dtype)逐位一致; vt-put 与逐字复刻的旧通用路径对拍: 9 目标 dtype × 3 mode(raise/clip/wrap) × 连续·偏移切片·转置 × 1:1/循环/多值 × 负索引越界, 按底层基数组比对; vt-sort 与 STABLE-SORT 参考实现逐位一致(含 NaN 压尾·±Inf·2D 按轴·f32/i64); 2 条机器无关复杂度护栏(put 1M÷200k ≤ 12×、sort 1M÷200k ≤ 9×，平方实现会分别给 25×); 1M put 5437ms(100k)→32ms, sort 137→121ms)"
SUITES[sort-radix-test]="136 排序族基数化与窄整型回归 (8 种实数 dtype 在插入/归并/基数三档下与稳定排序参照逐位一致(含 NaN 压尾·±0 相对次序·±Inf)+ argsort 置换与稳定性 + 窄整型 i8/u8/i16/u16 接入内核且 unique 走快路径 + 2D/3D 沿轴与转置/步进切片视图 + 复数 complex64/128 字典序排序与 argsort(含轴排序·NaN·边界阈值))"
SUITES[entry-equal-apply-test]="180 数据入口/相等判定/沿轴应用/外积回归 (from-array 与逐字复刻的旧实现按位模式对拍: 11 源元素类型(含 T 型/两种复数) × 11 目标 dtype × fast 两档, 值域含 NaN/±Inf/±0.0/2^53+1/u8 回绕; array-equal 与旧实现对拍 + 旧实现两处静默错值按 numpy 2.4.6 钉死(复数虚部、int64 2^54±1) + ±0.0/NaN/空/0维/布尔/int8-vs-uint8/5 种物理形态两两判等; apply-along-axis 与旧实现对拍(6 dtype × 5 形状轴 × 标量/1D 返回 + 转置·列视图·翻转·0 长度轴·func 返回视图); outer 与 einsum 对拍(7 dtype × 1D/2D/0维/0长度) + ±0/int32 溢出/int8 回绕按 numpy 钉死; 4 条机器无关倍率护栏; 1M 实测 from-array 266→7.0ms(38×)、array-equal 83→2.0ms(41×)、apply+sort 700→113ms(6.2×)、apply+copy 644→13ms(50×)、apply+sum 296→8ms(37×)、outer 14.3→1.6ms(9×))"
SUITES[random-exec-test]="108 随机数生成的按 dtype 填充内核 (vt-random/vt-random-uniform/vt-random-normal/vt-random-int 与逐字复刻的改动前实现 同 seed 逐位对拍(shape NIL/3/1000/4x5/2x3x4/0、f64/f32/int32/int16/int8/uint8/uint16/bool、low/high 含 ±0·low=high·整数·单精度·ratio、normal 三组 mean/std、0 维); vt-random-choice 三分支同 seed 对拍(均匀·加权 k=40 含张量 p·含零权重·单点权重·无放回无重复); shuffle/permutation 同 seed 对拍(2D 双轴·3D 三轴·转置视图写回·多重集不变·不改原张量); 语义(同 seed 可复现·不同 seed 不同·dtype/shape·拒绝整型·统计均值方差·加权经验频率±0.01); 6 条机器无关倍率护栏: uniform÷random-int ≤3×、choice均匀÷random-int ≤3×、normal÷uniform ≤10×、uniform÷vt-zeros ≤30×、choice加权÷均匀(k=500) ≤20×、shuffle÷permutation(1M) ≤12×; 1M 实测: uniform 208→7.5ms、normal 251→35、choice 均匀 273→10、choice 加权(k=1000) 2881→69、shuffle 1Mx8 974→118ms, 见 CONVENTIONS §7.4.16)"
SUITES[setops-merge-test]="90 集合运算归并 + 会员判定键就绪 (intersect/setdiff/union/setxor 与哈希参考实现 O(n+m) 对拍: 12 组边界（±0、NaN、±Inf、全重复、单元素、两侧空、2000 项多重复、全同值、转置视图、f32、int8 回退、i32、i64×f64 混合、20k 随机）; in1d/isin 与改动前闭包实现逐位对拍（f64/f32/i64/i32/int8/bool、NaN·±0·±Inf 值域、:invert、i64×f64、形状保持、空输入）; numpy 2.4.6 钉死 8 条（intersect/setdiff/union/setxor 的 ±0 与 NaN、NaN 折叠、空集）; 5 条机器无关倍率护栏: intersect ÷ (unique+unique) ≤ 1.4×、setxor ÷ intersect ≤ 1.2×、in1d(f32) ÷ in1d(f64) ≤ 3×、in1d 映射 ÷ 改动前闭包 ≤ 0.9×、in1d(规整值) ÷ in1d(随机值) ≤ 3×; 键退化实测 100k×10k: intersect 3088→25ms、in1d f64 3073→9ms（f64/f32 同, 平方→线性）; 归并实测 1M×100k: intersect 233→188ms、setdiff 245→202、union 324→205、setxor 493→195, 见 CONVENTIONS §7.4.15)"
SUITES[scalar-broadcast-perf-test]="96 广播标量（比较/判定/裁剪）回归 (比较族: 6 算子 × 7 种标量（0.5 单精度 / 0.5d0 / 1 / 1d0 / -1 / 2.5 / -0.0）与改动前的 vt-map 兜底逐位对拍, f32 与 i64 数组, 转置·翻转·列视图, 显式 :int8 掩码, 0 维, 两侧都 SIZE=1, :out 复用; isclose: 标量在右/在左/数组×数组/自定义 rtol·atol/0 维×0 维 与改动前闭包逐位对拍; clip·clip-tensor: 四组边界(含 min>max 的夹取顺序差异、±0、NaN、单精度、标量界与张量界、转置/翻转视图)各与自己改动前的算子对拍; numpy 2.4.6 钉死 NaN 比较/±0 判等/isclose 六个边界/clip 的 min>max 与 NaN 穿透; 3 条机器无关倍率护栏: 比较族与 isclose 的「标量档 ÷ 数组档 ≤ 2×」、vt-clip ÷ 改动前实现 ≤ 0.5×; 1M 实测 vt-< 标量 69→4.8ms、vt-isclose 标量 663→5.4ms、vt-count 64→5.5ms、vt-clip-tensor 41→15ms, 见 CONVENTIONS §7.4.14)"
SUITES[elementwise-named-perf-test]="113 逐元素算子「具名内联」回归 (8 个函数 rint/sinc/reciprocal/deg2rad/rad2deg/copysign/logaddexp/lerp: 新实现 ≡ 逐字复刻的改动前实现(仍走 vt-map 闭包路径) 逐位对拍, 覆盖 ±0.0 符号位/NaN/±Inf/整数输入/f32/:out/转置·翻转视图/广播/0 维/空; 13 条机器无关倍率护栏 old÷new; 1M 实测 rint 28.96→2.74ms、lerp 21.94→2.30、rad2deg 9.72→1.26、copysign 12.00→1.91、sinc 29.19→12.75, 全部 ≥10%)"
SUITES[view-consistency-test]="3548 物理形态无关性与分解纯函数性（换轴：随机输入 → 同一逻辑张量的不同物理形态 + 调用次数。A 视图一致性 1743 项：10 类视图(转置/翻转/子块/负步长/广播/转置后切片/单列/行反向/子块转置) × 45 函数 × 3 dtype 逐位相等 + 3D 全排列归约 + 算子不得改写视图；B :out 指向转置/负步长的写穿透与底层 buffer 镜像布局、out 与输入同一 buffer 的读写别名；C SVD 纯函数性（同输入两次逐位相等 + 不消费全局随机流，覆盖实数/:full-matrices/复数）；D 复数 SVD 的 U 必须酉（零奇异值列正交补全，含零矩阵/秩1/满秩/tall-full）；E VT-LSTSQ 契约（x 形状跟 b、residual 是平方和、无残差给 (0,) 空数组，实/复两版）；F eig/cholesky 只读下三角是 LAPACK 语义；G MATMUL 收缩轴校验（复数路径原先不校验，按 k 越界读 B 返回 1e77 量级的垃圾矩阵且无任何信号；实/复两路现在报同一条消息）；CONVENTIONS §17.10.22）"
SUITES[complex-test]="136 复数语义测试 (83 项 numpy 2.4.6 差分对照 + dtype 提升 100 格 + 分支切割/NaN/字典序/视图/out 契约/未支持报错 + 实数回归, 期望由 test/gen_complex_expected.py 生成)"
SUITES[test-all]="641 绝大多数函数的测试"
SUITES[example-smoke-test]="98 example/ 两个示例脚本冒烟 (example.lisp 106 个 test-* 全部 ASSERT 通过 + clvt-perf-test-examples 96 条正确性断言；只跑断言不跑基准。第 33 轮引入 :bool 后靠它翻出示例自身的 3 处问题: 9 条恒真的 (assert (vt-all ...)) / 全 NaN 时 nanmax 期望写错 / vt-extract 参数顺序反了) "
SUITES[core-test]="282 基础契约回归 (1 结构/199 函数语义/返回值形状/错误契约, 参照 CONVENTIONS)"
SUITES[differential-probes-test]="496 差分探针 vs numpy (期望内嵌逐项判定, 覆盖算术/超越/归约/索引/操纵/随机/错误路径)"
SUITES[differential-probes-test2]="405 第2阶段差分探针 vs numpy (导出符号 #200-#377: NaN统计/linalg分解/NN/随机/契约, 期望内嵌逐项判定)"
SUITES[manip-interop-test]="195 形状/视图/拼接/切片 跨语言互操作测试 (Lisp vt-save 落盘 + NumPy 逐位校验, 1000x1000 基准)"
SUITES[access-view-perf-test]="99 访问/切片/视图/连续性护栏 (A段 逐位一致: 形状乘积·连续判定·取数·写数全 dtype·只读判定·视图落地内容·拼接双路径 与参考实现对拍；B段 机器无关倍率: vt-ref÷%vt-ref-raw、setf÷raw、reshape/flip/slice÷transpose、contiguous-p÷transpose(含 rank 6)、拼接每元素代价；见 CONVENTIONS §7.4.5)"
SUITES[reduce-copy-perf-test]="58 非连续归约/跨 dtype 写入护栏 (A段 逐位一致: 同一逻辑数据的 6 种物理形态 × 6 种 dtype × 单轴/多轴/arg/keepdims 归约结果必须逐位相同 + 坐标级参考对拍 + 非连续 :out + 11×11 dtype 跨类型写入 ≡ ASTYPE；B段 机器无关倍率: 非连续归约÷整块收集、跨 dtype 写入÷ASTYPE、单轴÷全归约)"
SUITES[performance-bench]="性能基准测试 (1M 元素 / 1k×1k / 100×100 三档)"
SUITES[complex-bench]="复数层性能基准 (1M 元素: 算术/超越/归约/排序/比较/线代, 对照 float64 同规模; 见 CONVENTIONS §16.14)"
SUITES[bench-access-view]="访问/切片/视图/连续化/拼接 基准 (1M 次视图构造与单元素访问、1M 元素连续化、拼接各形态; 只打印耗时、不判定成败, 用于同机改前/改后对比, 口径见 CONVENTIONS §7.4.5)"

# 需要「Lisp 生成数据 + Python/NumPy 校验」两阶段流水线的套件
# 格式: PIPELINE_SUITES[name]="<阶段1 .lisp 文件> <阶段2 .py 文件>"
declare -A PIPELINE_SUITES
PIPELINE_SUITES[manip-interop-test]="vt-manip-interop-test.lisp verify_manip_numpy.py"

# ============================================================
# 运行列表 —— 测试的唯一入口
#   DEFAULT_ORDER : 默认执行的套件及其顺序
#   BENCH_SUITES  : 性能基准类，默认跳过，--all 时执行
# 启动时自检二者之并必须恰好覆盖 SUITES 的全部条目，防止新增测试文件后
# 忘记接线（历史上 legacy-coverage-test 曾被注册却从未纳入运行列表）。
# 新增测试的步骤：写 <name>.lisp（或流水线套件）→ 登记 SUITES →
# 加入下面两个列表之一。
# ============================================================
DEFAULT_ORDER=(
    core-test
    run_all_tests
    run_param_tests
    nested-test
    robustness-test
    coverage-gap-test
    comprehensive-test
    auto-compare-test
    numpy-compare-test
    extensions2-test
    nan-random-test
    property-test
    test-extensions
    simd-test
    perf-fastpath-test
    perf-simd-ew-test
    perf-reduce-pow-test
    strided-ew-simd-test
    test-overlap
    test-copy-into
    test-simd-batch-matmul
    gemm-avx512-test
    test-bug0
    test-ai-edge-cases
    memsafety-tests
    out-contig-tests
    shape-degenerate-tests
    property-strided-tests
    svd-fast-path-test
    linalg-fast-path-test
    error-contract-tests
    refactor-bugfix-tests
    contract-regression-test
    numpy-convention-tests
    out-contract-v2-test
    nan-broadcast-test
    uncovered-coverage-test
    extensions3-test
    extensions-opt-test
    fastmap-invariant-test
    complex-dispatch-test
    complex-reload-test
    dtype-weak-scalar-test
    complex-nan-inf-test
    complex-scan-axis-test
    scan-first-element-test
    cumulative-axis-test
    reduce-shape-axis-test
    degenerate-empty-test
    empty-axis-binning-test
    nn-core-sweep-test
    view-consistency-test
    access-view-perf-test
    reduce-copy-perf-test
    reduce-global-narrow-perf-test
    elementwise-named-perf-test
    search-act-perf-test
    scatter-quantile-cum-test
    put-sort-scale-test
    sort-radix-test
    entry-equal-apply-test
    scalar-broadcast-perf-test
    setops-merge-test
    random-exec-test
    complex-gap-test
    complex-matmul-perf-test
    complex-test
    complex-ops-test
    astype-cast-test
    order-stat-test
    cx-extreme-argsort-test
    cx-reduce-where-test
    complex-elementary-test
    selection-test
    nan-fused-test
    predicate-mask-perf-test
    complex-linalg-test
    setops-axis-trace-test
    einsum-gemm-layout-test
    legacy-coverage-test
    differential-probes-test
    differential-probes-test2
    bool-dtype-test
    io-interop-test
    io-exec-test
    manip-interop-test
    test-all
    example-smoke-test
)

BENCH_SUITES=(
    benchmark-copy
    performance-bench
    complex-bench
    bench-access-view
)

# ============================================================
# 辅助函数
# ============================================================

log() { echo -e "${CYAN}[INFO]${NC} $*"; }
ok()  { echo -e "${GREEN}[PASS]${NC} $*"; }
fail(){ echo -e "${RED}[FAIL]${NC} $*"; }
warn(){ echo -e "${YELLOW}[WARN]${NC} $*"; }
header() { echo -e "\n${BOLD}=== $* ===${NC}"; }

usage() {
    cat <<EOF
clvt 自动化测试运行器

用法: bash test/run-tests.sh [选项]

选项:
  无参数          运行所有默认套件 (跳过性能基准)
  --suite NAME    只运行指定测试套件
  --list          列出所有可用测试套件 (标注默认跳过项与流水线套件)
  --quick         跳过性能基准和慢速测试 (等同无参数)
  --all           运行所有测试包括性能基准 (benchmark-copy / performance-bench)
  --verbose       显示完整 SBCL 输出
  --skip-build    跳过「全系统零 WARNING」编译体检 (默认执行，约 1.5~2 分钟)
  --no-regen-probes
                  跳过「按本机 numpy 重生成差分探针期望」(默认执行)。
                  默认行为保证换机器/换 numpy 后探针不再因格式化漂移误报红，
                  代价是本轮探针变成「自洽基线」；CI 严格回归请用本选项。
  --help          显示此帮助信息

环境变量:
  SBCL            SBCL 可执行文件路径 (默认: sbcl)
  SBCL_DYNAMIC_SPACE_SIZE
                  SBCL 动态空间 MB (默认: 4096)。冷编译整个库时若用 SBCL
                  默认值可能 "Heap exhausted" 崩溃并报出无法追查的 ?/?
  TIMEOUT         每个测试超时秒数 (默认: 300)
  CLVT_TEST_OUT   流水线套件的产物目录 (默认: 临时目录，跑完自动清理)
  CLVT_SKIP_BUILD_CHECK
                  置 1 等价于 --skip-build
  CLVT_SKIP_PROBE_REGEN
                  置 1 等价于 --no-regen-probes

本脚本是 clvt 全部测试的唯一入口：test/ 下每个测试套件（含「Lisp 生成 +
NumPy 校验」两阶段流水线套件）都在此注册，启动时会自检运行列表是否覆盖
全部已注册套件。

示例:
  bash test/run-tests.sh
  bash test/run-tests.sh --list
  bash test/run-tests.sh --suite manip-interop-test
  bash test/run-tests.sh --suite contract-regression-test
  bash test/run-tests.sh --all --verbose
EOF
}

check_sbcl() {
    if ! command -v "$SBCL" &>/dev/null; then
        fail "SBCL 未找到。请安装 SBCL 或设置 SBCL 环境变量。"
        exit 1
    fi
    log "SBCL: $($SBCL --version 2>&1 | head -1)"
}

check_asdf() {
    log "检查 ASDF 注册..."
    "$SBCL" --noinform --non-interactive \
        --eval '(require :asdf)' \
        --eval '(format t "ASDF ~a~%" (asdf:asdf-version))' 2>/dev/null \
        || { fail "ASDF 加载失败"; exit 1; }
}

# ============================================================
# 编译体检门禁：整个系统必须「零 caught WARNING」地编译通过
#
# 为什么必须做：第十四轮发现一个裸 `"` 把 docstring 提前闭合，5 个英文单词
# 变成函数体里的 form（undefined variable ×5），编译器报了 20 条 WARNING，
# 而**运行期完全不报错**（SBCL 把未定义变量当 special 变量读，函数照样返回 T）。
# 也就是说：只要没人看编译输出，这类缺陷可以永久潜伏。括号检查查不出它
# （括号是平衡的），numpy 对拍也查不出（数值对）。唯一信号就是这些 WARNING。
#
# WARNING 与 STYLE-WARNING 分开统计：本仓现有 96 条 STYLE-WARNING 属
# 「unused variable / 未使用函数」这类噪音，不作为门禁（噪声化的门禁等于没门禁）；
# 但 WARNING（undefined variable / undefined function / 类型声明矛盾）一律拦。
#
# 代价：这一步会 `:force t` 重编译整个系统（约 1.5~2 分钟），随后各套件直接
# 复用刚生成的 fasl，所以总耗时基本不额外增加（原本第一个套件就要冷编译）。
# 需要跳过时用 --skip-build 或 CLVT_SKIP_BUILD_CHECK=1。
# ============================================================
check_build_warnings() {
    if [[ "${CLVT_SKIP_BUILD_CHECK:-0}" == "1" || "$skip_build" == true ]]; then
        warn "已跳过编译体检（CLVT_SKIP_BUILD_CHECK=1 / --skip-build）"
        return 0
    fi
    header "编译体检 — 零 WARNING + STYLE-WARNING 白名单"
    local log_file
    log_file="$(mktemp -t clvt-build-warn.XXXXXX)"
    # 注意：**不能**包 (handler-bind ((warning #'muffle-warning)) ...) ——
    # 那会把编译期告警一并吞掉，门禁就恒过 0 条（实测：包了之后本应 96 条
    # STYLE-WARNING 输出 0 条）。这里要的就是原始编译输出。
    if ! "$SBCL" --dynamic-space-size "$SBCL_DYNAMIC_SPACE_SIZE" --noinform \
            --non-interactive \
            --eval '(require :asdf)' \
            --eval "(push #p\"$PROJECT_DIR/\" asdf:*central-registry*)" \
            --eval '(asdf:compile-system :clvt :force t)' \
            > "$log_file" 2>&1; then
        fail "编译失败（非 WARNING 级错误），尾部输出："
        tail -30 "$log_file" | sed 's/^/    /'
        rm -f "$log_file"
        exit 1
    fi
    # WARNING 一律拦；STYLE-WARNING 走**白名单计数**（不是"不计"）。
    # 白名单只有两类、共 4 条，都是 SBCL 语义/本库 API 形态决定的，
    # 不是缺陷（见 CONVENTIONS §16.34.2）：
    #   · 3 条 `&OPTIONAL and &KEY found in the same lambda list`
    #     —— vt-where / vt-clip / vt-clamp 的位置参数形态；
    #   · 1 条 `Previously compiled call to CLVT:VT-P could not be inlined`
    #     —— 结构体访问器在 layout 已知前被调用（SBCL 自身给出的提示）。
    # 判据不是"总数 ≤ 4"（那会被一条消失+一条新增绕过），而是
    # **所有 STYLE-WARNING 都必须命中白名单**，且两类各自的条数钉死。
    local n_warn n_style n_api n_vtp
    n_warn=$(grep -c '^; caught WARNING:' "$log_file" 2>/dev/null || true)
    n_style=$(grep -c '^; caught STYLE-WARNING:' "$log_file" 2>/dev/null || true)
    n_api=$(grep -c '&OPTIONAL and &KEY found in the same lambda list' "$log_file" 2>/dev/null || true)
    n_vtp=$(grep -c 'Previously compiled call to CLVT:VT-P' "$log_file" 2>/dev/null || true)
    n_warn=${n_warn:-0}; n_style=${n_style:-0}; n_api=${n_api:-0}; n_vtp=${n_vtp:-0}
    if [[ "$n_warn" -gt 0 ]]; then
        fail "编译产生 $n_warn 条 WARNING（STYLE-WARNING $n_style 条）"
        echo "    最近的告警上下文："
        grep -n -B2 -A6 '^; caught WARNING:' "$log_file" | head -40 | sed 's/^/    /'
        echo "    → 完整日志: $log_file"
        echo "    → 典型根因: docstring 里有未转义的 \" ，把后续正文读成了代码。"
        return 1
    fi
    if [[ "$n_api" -ne 3 || "$n_vtp" -ne 1 || "$n_style" -ne $((n_api + n_vtp)) ]]; then
        fail "STYLE-WARNING 不在白名单内（总 $n_style；&OPTIONAL+&KEY $n_api/3，VT-P $n_vtp/1）"
        echo "    全部 STYLE-WARNING 上下文："
        grep -n -A3 '^; caught STYLE-WARNING:' "$log_file" | head -60 | sed 's/^/    /'
        echo "    → 完整日志: $log_file"
        echo "    → 白名单只有 §16.34.2 那 4 条；新出现的必须先修掉，"
        echo "      确实无法修的（如新增 API 用了 &OPTIONAL+&KEY）再同步改本脚本。"
        return 1
    fi
    ok "编译干净（WARNING 0；STYLE-WARNING $n_style 条 = 白名单 4 条）"
    rm -f "$log_file"
    return 0
}

check_python() {
    if command -v python3 &>/dev/null; then
        if python3 -c 'import numpy' &>/dev/null; then
            log "python3: numpy $(python3 -c 'import numpy;print(numpy.__version__)')"
            log "(numpy-compare-test 不再要求 torch，使用纯 numpy 实现)"
            return 0
        else
            warn "未找到 numpy，跳过 numpy-compare-test"
            return 1
        fi
    else
        warn "未找到 python3，跳过 numpy-compare-test"
        return 1
    fi
}

# ------------------------------------------------------------
# 差分探针基线：跑套件前按本机 numpy 重生成期望表
#
# 为什么需要：两个差分探针的期望是**内嵌在 .lisp 里的字面量**，由
# gen_probes.py / gen_probes2.py 生成。生成器输出会随 numpy 版本漂移
# （str(float) 的格式化、个别 libm 函数的末位），于是「仓库里的期望」与
# 「本机 numpy 的期望」可能差在第 16 位有效数字上：探针报红，而 diff 全是
# 格式化差异。换机器 / 换 numpy 后若不先重生成，红灯会被当成语义回归排查，
# 查半天发现是基线过期。
#
# 为什么单独一个阶段、而不是塞进 check_key_sync.py：那个门禁的职责是
# **比对**（重新生成 → 语义比对 → git checkout 还原），它的 finally 一定把
# 工作区还原成提交状态。要「把新基线留下」只能排在它后面单独做。
#
# 边界（必须讲清，否则探针会退化成自证）：
#   · 本阶段把文件写回工作区 → 本轮差分探针是「按本机 numpy 现生成的自洽
#     基线」，**不再是对提交期望的回归**。脚本会报出改了多少行。
#   · 语义漂移（不是格式化）在上一阶段 check_key_sync.py 就已 FAIL 退出，
#     走不到这里 —— 所以这里只可能刷新格式化差异。
#   · CI 或需要严格回归时用 --no-regen-probes：不重生成，直接用仓库内期望
#     判定，任何漂移都会红。
#   · 中间产物走 FUZZ_TMP 指到临时目录，跑完删掉，绝不污染工作区。
# ------------------------------------------------------------
regen_probes() {
    if [[ "${CLVT_SKIP_PROBE_REGEN:-0}" == "1" || "${skip_regen:-false}" == true ]]; then
        warn "已跳过探针重生成（--no-regen-probes）：按仓库内期望严格判定"
        return 0
    fi
    if [[ "$PY_AVAILABLE" == "0" ]]; then
        warn "无 python3/numpy，跳过探针重生成（探针套件将按仓库内期望判定）"
        return 0
    fi
    header "差分探针基线 — 按本机 numpy 重生成期望表"
    local changed=0 pair gen lisp before after numstat errlog side
    side="$(mktemp -d -t clvt-fuzz.XXXXXX)"
    for pair in "gen_probes.py:differential-probes-test.lisp" \
                "gen_probes2.py:differential-probes-test2.lisp"; do
        gen="${pair%%:*}"
        lisp="${pair##*:}"
        before="$(md5sum "$SCRIPT_DIR/$lisp" | cut -d' ' -f1)"
        errlog="$(mktemp -t clvt-gen.XXXXXX)"
        if ! FUZZ_TMP="$side" PYTHONDONTWRITEBYTECODE=1 \
                python3 "$SCRIPT_DIR/$gen" > /dev/null 2> "$errlog"; then
            fail "生成器执行失败: test/$gen"
            tail -5 "$errlog" | sed 's/^/    /'
            rm -f "$errlog"; rm -rf "$side"
            echo "    → 探针文件未被重写，继续跑会用陈旧期望，结果不可信；已中止。"
            return 1
        fi
        rm -f "$errlog"
        after="$(md5sum "$SCRIPT_DIR/$lisp" | cut -d' ' -f1)"
        if [[ "$before" == "$after" ]]; then
            ok "$lisp 与本机 numpy 一致（无需刷新）"
        else
            changed=$((changed + 1))
            numstat="$(git -C "$PROJECT_DIR" diff --numstat -- "test/$lisp" 2>/dev/null \
                        | awk '{print "+"$1" −"$2}' || true)"
            warn "$lisp 已按本机 numpy 刷新 ${numstat:-（已改写）}"
        fi
    done
    rm -rf "$side"
    if [[ "$changed" -gt 0 ]]; then
        warn "本轮差分探针是「自洽基线」，不是对提交期望的回归 —— 别把绿灯当回归证据。"
        warn "要严格判定用 --no-regen-probes（CI 建议）；"
        warn "确认刷新无误后请 git add test/differential-probes-test*.lisp 一并提交；"
        warn "想撤销刷新用 git checkout -- test/differential-probes-test*.lisp。"
    else
        ok "两个探针期望与本机 numpy 一致"
    fi
    return 0
}

# ------------------------------------------------------------
# 启动自检：运行列表必须恰好覆盖已注册套件
#   防止「文件写了、SUITES 登记了、却没人运行」的静默漏接线。
# ------------------------------------------------------------
check_suite_wiring() {
    local missing=() unknown=() name s found
    for name in "${!SUITES[@]}"; do
        found=0
        for s in "${DEFAULT_ORDER[@]}" "${BENCH_SUITES[@]}"; do
            [[ "$s" == "$name" ]] && { found=1; break; }
        done
        [[ $found -eq 1 ]] || missing+=("$name")
    done
    for s in "${DEFAULT_ORDER[@]}" "${BENCH_SUITES[@]}"; do
        [[ -n "${SUITES[$s]:-}" ]] || unknown+=("$s")
    done

    if [[ ${#missing[@]} -gt 0 ]]; then
        fail "以下套件已注册但未接入运行列表，请补进 DEFAULT_ORDER 或 BENCH_SUITES:"
        printf '  - %s\n' "${missing[@]}"
        return 1
    fi
    if [[ ${#unknown[@]} -gt 0 ]]; then
        fail "运行列表中出现了未注册到 SUITES 的套件:"
        printf '  - %s\n' "${unknown[@]}"
        return 1
    fi
    # 流水线套件的两个阶段文件必须存在，且阶段 1 文件不应与套件名同名（避免走错分支）
    for name in "${!PIPELINE_SUITES[@]}"; do
        local spec="${PIPELINE_SUITES[$name]}" lisp_rel py_rel
        read -r lisp_rel py_rel <<<"$spec"
        if [[ -z "${SUITES[$name]:-}" ]]; then
            fail "PIPELINE_SUITES 中出现未注册套件: $name"
            return 1
        fi
        [[ -f "${SCRIPT_DIR}/${lisp_rel}" ]] || { fail "流水线套件 $name 缺少阶段 1 文件: $lisp_rel"; return 1; }
        [[ -f "${SCRIPT_DIR}/${py_rel}"   ]] || { fail "流水线套件 $name 缺少阶段 2 文件: $py_rel";   return 1; }
    done
    return 0
}

# ------------------------------------------------------------
# 两阶段流水线套件
#   阶段 1: SBCL 加载 clvt 跑用例，把结果用 vt-save 落盘（.npy / .lisp），
#           并做 Lisp 端 oracle / 错误契约 / 落盘往返自检；
#   阶段 2: NumPy 读取落盘文件，逐用例比对 shape / dtype / 数值。
#   两个阶段都必须退出码为 0 才算通过。
# ------------------------------------------------------------
run_pipeline_suite() {
    local name="$1"
    local desc="${SUITES[$name]:-未知测试}"
    local spec="${PIPELINE_SUITES[$name]}"
    local lisp_rel py_rel
    read -r lisp_rel py_rel <<<"$spec"
    local lisp_file="${SCRIPT_DIR}/${lisp_rel}"
    local py_file="${SCRIPT_DIR}/${py_rel}"

    [[ -f "$lisp_file" ]] || { fail "测试文件不存在: $lisp_file"; return 1; }
    [[ -f "$py_file"   ]] || { fail "校验脚本不存在: $py_file";   return 1; }

    header "$name — $desc"

    if ! python3 -c 'import numpy' &>/dev/null; then
        warn "$name: 未找到 python3/numpy，跳过本轮"
        return 0
    fi

    # 输出目录：默认用临时目录，跑完即清理；用 CLVT_TEST_OUT 可指定以保留产物
    local out_dir own_out=0
    if [[ -n "${CLVT_TEST_OUT:-}" ]]; then
        out_dir="$CLVT_TEST_OUT"
        mkdir -p "$out_dir"
    else
        out_dir="$(mktemp -d "${TMPDIR:-/tmp}/clvt-interop.XXXXXX")"
        own_out=1
    fi

    local start_time end_time rc=0
    start_time=$(date +%s)

    log "阶段 1/2: Lisp 生成数据 (vt-save) + Lisp 端自检"
    log "  阶段 1 文件: $lisp_file"
    log "  输出目录   : $out_dir"
    local lisp_out="" lisp_code=0
    # 注意：--dynamic-space-size 是 C 运行时选项，必须排在 Lisp 选项
    # （--non-interactive 之后即报 "in the middle of Lisp options"）之前。
    #
    # 另外先钉死 *read-default-float-format* = SINGLE-FLOAT：测试文件里的
    # 期望值含裸浮点字面量，用户 .sbclrc 若改成 double-float，会把
    # 「期望值变 double、实得 single」误报成 FAIL（CONVENTIONS §16.18.6）。
    lisp_out=$(CLVT_TEST_OUT="$out_dir" "$SBCL" \
        --dynamic-space-size "$SBCL_DYNAMIC_SPACE_SIZE" \
        --noinform --non-interactive \
        --eval "(setf *read-default-float-format* 'single-float)" \
        --eval "(require :asdf)" \
        --eval "(push #p\"${PROJECT_DIR}/\" asdf:*central-registry*)" \
        --eval "(asdf:load-system :clvt)" \
        --eval "(load \"$lisp_file\")" \
        2>&1) || lisp_code=$?

    local n_gen="" lisp_pass="" lisp_fail=""
    n_gen=$(echo "$lisp_out"     | grep -oP '生成成功用例:\s*\K[0-9]+'        | tail -1 || true)
    lisp_pass=$(echo "$lisp_out" | grep -oP 'Lisp 自检：PASS=\K[0-9]+'        | tail -1 || true)
    lisp_fail=$(echo "$lisp_out" | grep -oP 'Lisp 自检：PASS=[0-9]+ FAIL=\K[0-9]+' | tail -1 || true)

    if [[ $lisp_code -ne 0 ]]; then
        fail "阶段 1/2 失败 (exit=$lisp_code): 生成 ${n_gen:-?} 个用例, Lisp 自检 PASS=${lisp_pass:-?} FAIL=${lisp_fail:-?}"
        echo "$lisp_out" | grep -E "FAIL|错误|Error" | head -15
        warn "阶段 1 输出末尾 20 行（含 Lisp 报错/回溯）："
        echo "$lisp_out" | tail -20 | sed 's/^/    /'
        rc=1
    else
        ok "阶段 1/2 通过: 生成 ${n_gen:-?} 个用例, Lisp 自检 ${lisp_pass:-?} 通过 / ${lisp_fail:-0} 失败"
    fi

    if [[ $rc -eq 0 ]]; then
        log "阶段 2/2: NumPy 逐位校验 (shape / dtype / 数值)"
        log "  阶段 2 文件: $py_file"
        local py_out="" py_code=0
        py_out=$(CLVT_TEST_OUT="$out_dir" python3 "$py_file" 2>&1) || py_code=$?

        local py_total="" py_pass="" py_fail="" py_dev="" py_missing=""
        py_total=$(echo "$py_out"   | grep -oP '总计:\s*\K[0-9]+'                    | tail -1 || true)
        py_pass=$(echo "$py_out"    | grep -oP '通过:\s*\K[0-9]+'                    | tail -1 || true)
        py_fail=$(echo "$py_out"    | grep -oP '失败:\s*\K[0-9]+'                    | tail -1 || true)
        py_dev=$(echo "$py_out"     | grep -oP '已知差异:\s*\K[0-9]+'                | tail -1 || true)
        py_missing=$(echo "$py_out" | grep -oP '缺参考:\s*\K[0-9]+'                  | tail -1 || true)

        if [[ $py_code -eq 0 ]]; then
            ok "阶段 2/2 通过: ${py_pass:-?}/${py_total:-?} 逐位一致, 失败 ${py_fail:-0}, 已知差异 ${py_dev:-0}, 缺参考 ${py_missing:-0}"
        else
            fail "阶段 2/2 失败 (exit=$py_code): ${py_pass:-?}/${py_total:-?} 一致, 失败 ${py_fail:-?}, 缺参考 ${py_missing:-?}"
            echo "$py_out" | grep -E "^\[FAIL|^ *\[FAIL" | head -15
            rc=1
        fi
    fi

    end_time=$(date +%s)

    if [[ $own_out -eq 1 ]]; then
        rm -rf "$out_dir"
    else
        log "保留输出目录（CLVT_TEST_OUT=$out_dir）"
    fi

    if [[ $rc -eq 0 ]]; then
        ok "$name: 用例 ${n_gen:-?} 个 + Lisp 自检 ${lisp_pass:-?} 项 + NumPy 逐位校验 ${py_pass:-?}/${py_total:-?}, $((end_time - start_time))s"
    else
        fail "$name: 失败, $((end_time - start_time))s"
    fi
    return $rc
}

# 套件调度：流水线套件走 run_pipeline_suite，其余走 run_lisp_suite
run_suite() {
    if [[ -n "${PIPELINE_SUITES[$1]:-}" ]]; then
        run_pipeline_suite "$1"
    else
        run_lisp_suite "$1"
    fi
}

# 运行单个 lisp 测试套件（单文件形态）
run_lisp_suite() {
    local name="$1"
    local file="${SCRIPT_DIR}/${name}.lisp"
    local desc="${SUITES[$name]:-未知测试}"

    if [[ ! -f "$file" ]]; then
        fail "测试文件不存在: $file"
        return 1
    fi

    header "$name — $desc"
    log "文件: $file"
    log "运行中..."

    local start_time
    start_time=$(date +%s)

    local output
    local exit_code=0
    output=$("$SBCL" \
        --dynamic-space-size "$SBCL_DYNAMIC_SPACE_SIZE" \
        --noinform --non-interactive \
        --eval "(setf *read-default-float-format* 'single-float)" \
        --eval "(require :asdf)" \
        --eval "(push #p\"${PROJECT_DIR}/\" asdf:*central-registry*)" \
        --eval "(asdf:load-system :clvt)" \
        --eval "(load \"$file\")" \
        2>&1) || exit_code=$?

    local end_time
    end_time=$(date +%s)
    local duration=$((end_time - start_time))

    # 提取测试结果
    # 兼容多种输出格式：
    #   1) Total: N / Pass: N / Fail: N   (大多数套件)
    #   2) 通过: N  失败: M               (out-contract-v2-test)
    #   3) 汇总：通过 N / 失败 M          (nan-broadcast-test)
    local total pass fail_count skip
    total=$(echo "$output" | grep -oP 'Total:\s*\K[0-9]+' | tail -1 || echo "?")
    pass=$(echo "$output" | grep -oP 'Pass:\s*\K[0-9]+' | tail -1 || echo "?")
    fail_count=$(echo "$output" | grep -oP 'Fail:\s*\K[0-9]+' | tail -1 || echo "?")
    # 格式 2/3 兜底：通过 N（可带全角冒号） / 失败 M
    if [[ "$pass" == "?" ]]; then
        pass=$(echo "$output" | grep -oP '通过[：:]?\s*\K[0-9]+' | tail -1 || echo "?")
    fi
    if [[ "$fail_count" == "?" ]]; then
        fail_count=$(echo "$output" | grep -oP '失败[：:]?\s*\K[0-9]+' | tail -1 || echo "?")
    fi
    # 格式 4：PASS=N / FAIL=M（core-test 测试汇总 / differential-probes-test 差分探针汇总）
    if [[ "$pass" == "?" ]]; then
        pass=$(echo "$output" | grep -oP 'PASS=\K[0-9]+' | tail -1 || echo "?")
    fi
    if [[ "$fail_count" == "?" ]]; then
        fail_count=$(echo "$output" | grep -oP 'FAIL=\K[0-9]+' | tail -1 || echo "?")
    fi
    # 由 pass/fail 反推 total
    if [[ "$total" == "?" && "$pass" != "?" && "$fail_count" != "?" ]]; then
        total=$((pass + fail_count))
    fi
    skip=$(echo "$output" | grep -oP 'Skip:\s*\K[0-9]+' | tail -1 || echo "0")

    # 判断结果
    if [[ $exit_code -eq 0 ]] && [[ "$fail_count" == "0" || "$fail_count" == "?" ]]; then
        if [[ "$total" != "?" ]]; then
            ok "$name: $pass/$total 通过 (${duration}s)"
        else
            ok "$name: 完成 (${duration}s)"
        fi
        return 0
    else
        fail "$name: $pass/$total 通过, $fail_count 失败 (exit=$exit_code, ${duration}s)"

        # 显示失败详情
        if [[ -n "$VERBOSE" ]]; then
            echo "$output" | grep -E "❌|FAIL|Failed|error" | head -20
        else
            echo "$output" | grep -E "❌|Failed" | head -10
        fi
        # 计数完全解析不出（通常意味着进程异常退出/被信号终止）时，直接给出
        # 原始输出尾部——否则失败会变成一句无法追查的 "?/?"。
        if [[ "$total" == "?" && "$pass" == "?" && "$fail_count" == "?" ]]; then
            warn "无法从输出解析测试计数（exit=$exit_code），以下为输出末尾 20 行："
            echo "$output" | tail -20 | sed 's/^/    /'
        fi
        return 1
    fi
}

# ============================================================
# 主流程
# ============================================================

main() {
    local suites_to_run=()
    local run_benchmarks=false
    local specific_suite=""
    local skip_build=false
    local skip_regen=false

    # 解析参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            --suite)
                specific_suite="$2"
                shift 2
                ;;
            --list)
                header "可用测试套件（共 $((${#DEFAULT_ORDER[@]} + ${#BENCH_SUITES[@]})) 个）"
                echo -e "  ${BOLD}[默认执行]${NC}"
                for name in "${DEFAULT_ORDER[@]}"; do
                    local mark=""
                    [[ -n "${PIPELINE_SUITES[$name]:-}" ]] && mark=" ${CYAN}[两阶段: Lisp+NumPy]${NC}"
                    echo -e "    $name — ${SUITES[$name]:-未知}$mark"
                done
                echo -e "  ${BOLD}[性能基准，默认跳过；--all 执行]${NC}"
                for name in "${BENCH_SUITES[@]}"; do
                    echo "    $name — ${SUITES[$name]:-未知}"
                done
                exit 0
                ;;
            --quick)
                run_benchmarks=false
                shift
                ;;
            --all)
                run_benchmarks=true
                shift
                ;;
            --verbose)
                VERBOSE=1
                shift
                ;;
            --skip-build)
                skip_build=true
                shift
                ;;
            --no-regen-probes)
                skip_regen=true
                shift
                ;;
            --help|-h)
                usage
                exit 0
                ;;
            *)
                warn "未知选项: $1"
                usage
                exit 1
                ;;
        esac
    done

    # 检查环境
    check_sbcl
    PY_AVAILABLE=0
    check_python && PY_AVAILABLE=1 || true

    # 防漂移门禁（静态，秒级）：ref_compute key 约定 + 探针 codegen 同步。
    # 历史上 key 漂移曾两次发生（gen_all_tests/gen_param_tests 旧架构遗留），
    # 该检查确保任何漂移在跑套件前即被拦截并给出明确报因。
    if command -v python3 &>/dev/null; then
        if ! python3 "$SCRIPT_DIR/check_key_sync.py"; then
            fail "测试工具链 key 同步检查未通过（先修复漂移再运行套件，详见上方输出）"
            exit 1
        fi
    fi

    # 差分探针基线刷新（必须排在 check_key_sync 之后：那个门禁会
    # git checkout 还原工作区，排在它前面写的基线会被抹掉）。
    if ! regen_probes; then
        fail "探针基线刷新失败（生成器有 bug 时宁可中止，也不要用陈旧期望跑）"
        exit 1
    fi

    # 文档/注释一致性门禁（静态，秒级）：代码注释不得带轮次编号、
    # §引用必须可解析、§16.x 编号必须递增、HISTORY.md 必须接入。
    if ! python3 "$SCRIPT_DIR/check_docs.py"; then
        fail "文档/注释一致性检查未通过（详见上方输出）"
        exit 1
    fi

    # 编译体检：整个系统必须零 WARNING 编译通过（细节见 check_build_warnings）
    if ! check_build_warnings; then
        fail "编译体检未通过（先消除 WARNING 再跑套件；临时跳过用 --skip-build）"
        exit 1
    fi

    # 运行列表自检：每个已注册套件都必须被接线（防「写了却没人跑」的漏接线）
    if ! check_suite_wiring; then
        fail "套件接线自检未通过（见上方输出）"
        exit 1
    fi

    header "clvt 自动化测试"
    log "项目目录: $PROJECT_DIR"
    log "测试目录: $SCRIPT_DIR"
    log "时间: $(date '+%Y-%m-%d %H:%M:%S')"

    # 确定要运行的测试
    if [[ -n "$specific_suite" ]]; then
        if [[ -z "${SUITES[$specific_suite]+x}" ]]; then
            fail "未知测试套件: $specific_suite"
            echo "可用套件: ${!SUITES[*]}"
            exit 1
        fi
        suites_to_run=("$specific_suite")
    else
        # 唯一入口：按 DEFAULT_ORDER 顺序运行；--all 追加性能基准套件
        suites_to_run=("${DEFAULT_ORDER[@]}")
        if [[ "$run_benchmarks" == true ]]; then
            suites_to_run+=("${BENCH_SUITES[@]}")
        fi
    fi

    # python/numpy 不可用时移除依赖 NumPy 的套件
    if [[ "$PY_AVAILABLE" == "0" ]]; then
        local filtered=()
        for s in "${suites_to_run[@]}"; do
            case "$s" in
                numpy-compare-test|manip-interop-test) ;;
                *) filtered+=("$s") ;;
            esac
        done
        suites_to_run=("${filtered[@]}")
    fi

    log "将运行 ${#suites_to_run[@]} 个测试套件"
    echo ""

    # 运行测试
    local total_suites=0
    local passed_suites=0
    local failed_suites=0
    local failed_names=()
    local overall_start
    overall_start=$(date +%s)

    for suite in "${suites_to_run[@]}"; do
        total_suites=$((total_suites + 1))
        if run_suite "$suite"; then
            passed_suites=$((passed_suites + 1))
        else
            failed_suites=$((failed_suites + 1))
            failed_names+=("$suite")
        fi
        echo ""
    done

    local overall_end
    overall_end=$(date +%s)
    local overall_duration=$((overall_end - overall_start))

    # 总结
    header "测试总结"
    echo ""
    echo -e "  运行套件: ${BOLD}$total_suites${NC}"
    echo -e "  通过:     ${GREEN}$passed_suites${NC}"
    echo -e "  失败:     ${RED}$failed_suites${NC}"
    echo -e "  总耗时:   ${BOLD}${overall_duration}s${NC}"
    echo ""

    if [[ $failed_suites -gt 0 ]]; then
        fail "失败的套件:"
        for name in "${failed_names[@]}"; do
            # 注意: set -u 下对不存在的 key 取值会报 unbound variable，必须给默认值
            echo -e "  ${RED}✗${NC} $name — ${SUITES[$name]:-未知测试}"
        done
        echo ""
        exit 1
    else
        ok "所有测试通过! ✅"
        exit 0
    fi
}

# ============================================================
# 入口
# ============================================================
VERBOSE="${VERBOSE:-}"
main "$@"
