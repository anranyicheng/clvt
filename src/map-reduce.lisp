;;;; map-reduce.lisp — 逐元素映射与归约核心
;;;
;;; 执行层选路规则（对每个核心操作提供至少两条路径）：
;;;   快路径   输入/输出连续、dtype 匹配、形状对齐 → 编译期内联循环/SIMD/并行
;;;   通用路径 strides 遍历（%inline*-strided 系列，支持任意 strides）→ 正确性兜底
;;;   vt-map   任意 dtype/形状组合 → funcall 闭包，语义基准
;;; 三条路径的输出必须逐位相同；路径选择基于运行时检查，不基于编译期假设。
;;; 连续性只影响性能，绝不影响正确性。

(in-package :clvt)

;;; ------------------------------------------------------------------
;;; SIMD 逐元素钩子（§8.3 快路径钩子模式）
;;;
;;; 声明在本文件（选路点所在），由 `simd-ew.lisp` 在加载时 setf 注册。
;;; 钩子约定与 GEMM 那组一致：返回 T = 已接管，NIL = 回退到标量内联循环。
;;; 之所以走钩子而不是直接调用，是因为本文件早于 `simd-ew.lisp` 编译 ——
;;; 直接调用会引入前向依赖（§8.2）。
;;; ------------------------------------------------------------------
(defvar *simd-ew2-fn* nil
  "二元逐元素 SIMD 快路径钩子：(OP A B RES) → T/NIL。")
(defvar *simd-ew1-fn* nil
  "一元逐元素 SIMD 快路径钩子：(OP A RES) → T/NIL。")
(defconstant +simd-run-min+ 32
  "非连续内层 run 短于它就不进向量内核。

   每行一次函数调用 + 一次 (CASE KIND) 分派约 20ns，摊到 32 个元素上
   是 0.6ns/元素，已经小于标量内层环的单元素代价；再短就摊不薄了。
   这个数是实测的拐点（run=16 时倍率掉到 1.1× 以下）。")

(defvar *simd-ew2-run-fn* nil
  "非连续视图「内层 run」的 SIMD 钩子：(OP LT N D0 D1 OD A0 B0 O0) → T/NIL。

   与上面两个钩子的区别：它不接收张量，只接收已经算好的缓冲区与三个起点
   —— 起点是外层 odometer 的中间量。非连续内联路径每行调用一次，
   run 长度 ≥ `+simd-run-min+` 才启用。")

(eval-when (:compile-toplevel :load-toplevel :execute)
  (defparameter +vt-elem-types+
    '(double-float single-float
      (signed-byte 64) (signed-byte 32)
      (signed-byte 16) (signed-byte 8)
      (unsigned-byte 16) (unsigned-byte 8))
    "全部 8 种 dtype 对应的 CL 数组元素类型（顺序：宽 → 窄，命中概率降序）。")

  (defparameter +vt-mask-out-types+
    '((unsigned-byte 8))
    "窄整型输出类型矩阵。布尔（`:bool`）与 `:uint8` 的物理元素类型都是
     `(unsigned-byte 8)`，而比较/逻辑/谓词运算的**默认**结果 dtype 是
     `:bool`（CONVENTIONS §17），因此这里只需要 ub8 一格：
     显式 `:dtype :int8` 的罕见用法仍由 vt-map 兜底（语义相同，仅性能差异）。
     矩阵保持单元素是有意的：每多一格就多一份完整内联循环，而
     vt-fast-map 在库内有 200+ 展开点，盲扩会让编译期代码量指数级放大
     （实测 8x8 全展开会直接 Heap exhausted）。")

  (defparameter +vt-strided-elem-types+
    '(double-float single-float (signed-byte 64) (signed-byte 32))
    "非连续/广播快路径支持的元素类型。窄整型的非连续运算属罕见路径，
     走 vt-map 兜底（语义不变，仅性能差异），以控制展开体积。")

  (defparameter +vt-mask-in-types+
    '(double-float single-float (signed-byte 64) (signed-byte 32) (unsigned-byte 8))
    "窄整型输出时可配的输入类型（数据源；更窄的整型输入仍走同类型路径）。

     `(UNSIGNED-BYTE 8)` 这一格服务的是 **`:bool` / `:uint8` 输入**：谓词族
     （`vt-nonzero-p` / `vt-positive-p` / `vt-zero-p` …）在布尔掩码上再取掩码
     是最常见的链路（`vt-count-nonzero`、`vt-where` 单参形式、逻辑运算），
     而 `:bool` 与 `:uint8` 的物理类型同为 ub8 —— 缺了这一格，整条链会静默
     退回 `vt-map` 的闭包路径，1M 元素实测 11~12ms（同类 float64 输入 1.8ms）。
     只加一格而不是补全 4 个窄整型，是为了控制 `vt-fast-map` 200+ 展开点的
     代码体积（矩阵每加一行，三个掩码宏各多一份完整循环体）。")

  ;; ------------------------------------------------------------------
  ;; 复数元素类型（CONVENTIONS §16.14 执行层）
  ;;
  ;; 为什么不把复数塞进 +vt-elem-types+ 的 8 路广播：vt-fast-map 在库内
  ;; 有 200+ 展开点，每个展开点都复制一份完整循环体；把 8 路扩成 10 路
  ;; 会让编译期代码量 +25%、镜像膨胀（历史实测 8x8 全展开直接 Heap exhausted）。
  ;;
  ;; 折中：**只对热算子**（+ - * / 与一元数学核）追加 2 个复数分支，
  ;; 由 +cx-inline-ops+ 白名单在宏展开期决定。实测约 30 个展开点受影响，
  ;; 换来复数算术从「泛型 walker」降到「类型声明驱动的普通循环」。
  ;; ------------------------------------------------------------------
  (defparameter +cx-elem-types+
    '((complex double-float) (complex single-float))
    "(complex128 / complex64) 的 CL 元素类型。")

  (defparameter +cx-inline-ops+
    '(;; 三角/反三角：**只走 %cop-***（第 23 轮内核化）。
      ;; 裸名 `tan tanh asin acos asinh acosh` 已从白名单移除 ——
      ;; 它们会展开成 SBCL 的通用复数实现（1M c128 慢 3~15 倍，且
      ;; 在分支切割/NaN 上与 numpy 不一致，见 §16.14.5）。
      %cop-tan %cop-tanh %cop-asin %cop-acos %cop-asinh %cop-acosh
      ;; 保留走 CL 的这几个：实测与 numpy 逐点一致且单价可接受
      ;; （sin/cos/exp 约 50/50/39 ms，sinh/cosh 同量级）
      %cop-atanh exp sin cos atan sinh cosh
      + - * / abs sqrt log log2 log10 square reciprocal signum
      %cop-sqrt %cop-log %cop-log2 %cop-log10 %cop-square %cop-recip
      %cop-signum %cop-abs %cconj %cop-neg
      ;; v1.3：补齐算子（复数的 expm1 / log1p / sinc / sign）
      %cop-expm1 %cop-log1p %cop-sinc %cop-sign
      ;; 极值族：vt-maximum / vt-minimum / vt-fmax / vt-fmin 的复数分支
      %cop-max %cop-min %cop-fmax %cop-fmin
      ;; 三角/反三角内核：调用点全部在 (when (%cx-any-p …) …) 守卫之内
      %cop-tan %cop-tanh %cop-asin %cop-acos %cop-asinh %cop-acosh
      %cx-eq-flag %cx-ne-flag %cx-lt-flag %cx-le-flag %cx-gt-flag %cx-ge-flag
      %cx-nan-flag %cx-inf-flag %cx-finite-flag)
    "允许生成复数内联分支的算子白名单。

     只有**语义与元素类型无关**的算子才可列入：它们在内联循环里被直接
     作用在 (complex double-float) 槽位上。未列入的算子仍走 vt-map 兜底
     （语义相同，仅性能差异，铁律 2）。")

  (defparameter +cx-real-only-arities+
    '((atan . (2)))
    "「某些实参个数下只接受实数」的算子表：OP → 实数专用实参个数列表。

     CL 的 ATAN 有两个身份：一元 (atan z) 对复数有定义（主值），
     二元 (atan y x) 是 arctan2，**只对实数定义**（numpy.arctan2 亦然）。
     白名单按算子名放行复数分支，若不按 ARITY 细分，二元用法就会被内联成
     `(atan (aref 复数数组) (aref 复数数组))` —— SBCL 的 arctan2 派生器
     把两个实参断言为 REAL，与实参的复数类型冲突，于是编译期 WARNING、
     COMPILE-FILE 返回 failure-p=T。")

  (defun %cx-inline-op-p (op &optional arity)
    "OP 是否允许生成复数内联分支。ARITY 为实参个数（省略则不按 arity 过滤）。"
    (and op (symbolp op)
         (member op +cx-inline-ops+ :test #'eq)
         (not (and arity (member arity (cdr (assoc op +cx-real-only-arities+)))))))

  (defparameter +cx-only-ops+
    '(;; 复数标量内核（src/complex-kernels.lisp）：只被复数分派路径调用
      %cop-sqrt %cop-log %cop-log2 %cop-log10 %cop-square %cop-recip
      %cop-signum %cop-abs %cop-neg
      %cop-expm1 %cop-log1p %cop-sinc %cop-sign
      ;; 极值族：调用点全部在 `(when (%cx-any-p …) …)` 守卫之内，实数进不来
      %cop-max %cop-min %cop-fmax %cop-fmin
      ;; 三角/反三角内核：调用点全部在 (when (%cx-any-p …) …) 守卫之内
      %cop-tan %cop-tanh %cop-asin %cop-acos %cop-asinh %cop-acosh %cop-atanh
      ;; 复数比较 / 谓词内核：调用点全部在 `(when (%cx-any-p …) …)` 守卫之内，
      ;; 实数输入根本进不来
      %cx-eq-flag %cx-ne-flag %cx-lt-flag %cx-le-flag %cx-gt-flag %cx-ge-flag
      %cx-nan-flag %cx-inf-flag %cx-finite-flag)
    "**只接受复数实参**的内核集合（语义白名单，不是名字前缀）。

     对它们生成「实数元素类型分支」是错的，也是 717990d 之后编译失败的
     根因之一：这些内核恒返回复数，实数分支会把复数结果交给只接受 REAL 的
     %COERCE-INT* 或 `coerce` 到 FLOAT —— 编译期类型断言冲突 → WARNING →
     COMPILE-FILE failure-p=T。语义上这些分支也是死代码（上游守卫保证只有
     复数输入才进快路径）。

     为什么必须逐个列名字、不能用 `%COP-` / `%CX-` 前缀判：
       **%CCONJ 不在此表**。vt-conj 对**实数**输入是活路径
       （complex.lisp: `(vt-fast-map #'%cconj in ...)`，实数原样返回），
       用前缀规则会把它的 8 个实数分支整个砍掉、退化成 vt-map 的 funcall ——
       实测 2M float64：2.4 ns/元素 → 11.2 ns/元素（4.6×）。
       新增内核必须手工登记：漏登记的后果是编译期 WARNING（构建门禁立刻
       抓到），而不是静默错误。")

  (defun %cx-only-op-p (op)
    (and op (symbolp op) (member op +cx-only-ops+ :test #'eq)))

  (defun %cx-element-type-p (lt)
    "LT 是否为复数元素类型（(complex double-float) / (complex single-float)）。"
    (and (consp lt) (eq (car lt) 'complex)))

  (defun %cx-arity (args)
    "ARGS=(OP 输入… RES) → 实参个数。"
    (- (length args) 2))

  (defun %cx-branches-p (args)
    "由 ARGS=(OP 输入… RES) 推出「是否生成复数分支」：按算子 + 实参个数判定。"
    (%cx-inline-op-p (first args) (%cx-arity args)))

  (defun %elem-type-cond (res-form kernel-name args &key)
    "生成按 RES 元素类型分派的 COND 子句列表（连续快路径）。

     分支生成规则（两条，都是为了让 717990d 之后的代码既正确又编得过）：
       1. 复数专用内核（%cx-only-op-p）**不生成实数分支** —— 它们的函数体
          对参数带 COMPLEX 断言，塞进实数分支就是静态类型冲突，编译期
          WARNING → ASDF 直接失败。
       2. 复数分支只在 %cx-branches-p 为真时追加（白名单 + 实参个数），
          顺序在实数之后（复数命中率低，实数分支更短、预测更友好）。

     判定条件**只看 RES 的元素类型，不校验输入**：能进这条内联路径的
     前置条件是 vt-fast-map 的 dtype-check（全部输入与结果的 VT-DTYPE
     相等），而 dtype 与物理元素类型在本库一一对应，所以输入的元素类型
     必然也是 LT，内核里的 `(the (simple-array LT (*)) (vt-data 输入))`
     断言恒真。再把输入类型也判一遍是纯冗余（实测给 vt-< 多加约 120 条
     指令、零收益），真正需要校验输入的是 %VT-MASK*-FAST —— 那两条路的
     输入/输出 dtype 本来就可以不同。"
    (append
     (unless (%cx-only-op-p (first args))
       (loop for lt in +vt-elem-types+
             collect `((equal (array-element-type ,res-form) ',lt)
                       (,kernel-name ,lt ,@args))))
     (when (%cx-branches-p args)
       (loop for lt in +cx-elem-types+
             collect `((equal (array-element-type ,res-form) ',lt)
                       (,kernel-name ,lt ,@args))))))

  (defun %elem-type-cond-strided (res-form kernel-name args &key)
    "生成按 RES 元素类型分派的 COND 子句列表（非连续/广播快路径）。
     分支生成规则与判定条件同 %elem-type-cond。"
    (append
     (unless (%cx-only-op-p (first args))
       (loop for lt in +vt-strided-elem-types+
             collect `((equal (array-element-type ,res-form) ',lt)
                       (,kernel-name ,lt ,@args))))
     (when (%cx-branches-p args)
       (loop for lt in +cx-elem-types+
             collect `((equal (array-element-type ,res-form) ',lt)
                       (,kernel-name ,lt ,@args)))))))

;;; ------------------------------------------------------------------
;;; 逐元素映射：vt-map
;;; ------------------------------------------------------------------

(defun %scalar-fits-p (value dtype)
  "VALUE（Lisp 数）放进 DTYPE 是否**不改变值**。
   整数要查区间（999000 塞进 int8 会变成 -8，比较结果全错）；
   浮点/复数只关心舍入，而循环本来就要按结果 dtype 存，故一律放行。"
  (if (not (integerp value))
      t
      (case dtype
        (:int8   (<= -128 value 127))
        (:int16  (<= -32768 value 32767))
        (:int32  (<= (- (expt 2 31)) value (1- (expt 2 31))))
        (:uint8  (<= 0 value 255))
        (:uint16 (<= 0 value 65535))
        (t t))))

(declaim (inline %weak-cast-needed-p))
(defun %weak-cast-needed-p (x final-dtype others)
  "X 是否应当预转成 FINAL-DTYPE。五个条件：

   1. SIZE = 1（只处理广播标量，大数组预转会多一次全量拷贝）；
   2. dtype 与结果不同（否则无事可做）；
   3. 种类秩 源 ≤ 目标（int< float< complex，只走无损方向；float→int
      会截断，把 `(vt-< f64数组 1.5)` 的 int8 掩码运算算错）；
   4. 整数值装得下（999000 塞进 int8 变成 -8，argwhere 会数出 999911）；
   5. 这一组输入里**至少有一个真张量**（SIZE>1）。全标量时没有「要对齐的
      大数组」，预转纯属添乱 —— `(vt-complex 1.0d0 2.0d0)` 内部就是
      `(vt-map #'complex 1.0 2.0 :dtype :complex128)`，把实参转成复数会让
      构造函数收到 #C(1 0) 而报 \"is not of type REAL\"。"
  (and (= (vt-size x) 1)
       (not (eq (vt-dtype x) final-dtype))
       (<= (%dtype-kind-rank (vt-dtype x)) (%dtype-kind-rank final-dtype))
       ;; x 为 :bool 时 VT-ITEM 给 T/NIL（§17.8），%SCALAR-FITS-P 对非整数
       ;; 一律放行 —— 这里正确：布尔标量的 0/1 装进任何数值 dtype 都无损。
       (%scalar-fits-p (vt-item x) final-dtype)
       (some (lambda (y) (> (vt-size y) 1)) others)))

;;; ------------------------------------------------------------------
;;; 二元算子的统一入口（NEP 50 弱标量的「最后一公里」）
;;;
;;; **为什么与 %WEAK-CAST1 同文件**：本文件就是弱标量机制的家 ——
;;; `vt-map` / `vt-fast-map` 在这里接 `%op-final-dtype`，单元素预转
;;; `%weak-cast1` 也在这里。两个封装必须早于 indexing.lisp（`vt-where`）
;;; 与 elementwise*.lisp（`vt--` / `vt-pow` / `vt-atan2` …），而 map-reduce
;;; 排在它们全部之前。
;;;
;;; 不放在 dtype.lisp：那两个函数要读 `(vt-dtype …)`，`VT` 结构体在
;;; core.lisp 才定义、core 又排在 dtype 之后。写在 dtype.lisp 里会让
;;; `(declaim (inline vt-dtype …))` 多出一条「Proclaiming VT-DTYPE to be
;;; INLINE, but N calls were previously compiled」，把编译体检（§16.34.2，
;;; STYLE-WARNING 白名单恰好 4 条）判红。
;;;
;;; §16.31 把弱标量接进了 `vt-map` / `vt-fast-map` / `vt-/` / `vt-maximum`，
;;; 但漏掉了**自己先算 dtype 再把已 ensure 的值往下传**的那批函数：
;;; `vt--`、`vt-pow` 的张量指数分支、`vt-atan2`、`vt-hypot`、`vt-gcd`、
;;; `vt-lcm`、`vt-logaddexp`、`vt-copysign`、`vt-nextafter`、`vt-float-power`。
;;; 它们的共同错误是拿 `(vt-dtype (ensure-vt 标量))` 参与 promote ——
;;; ensure 之后标量成了 float64/complex128 的 0 维张量，身份没了，于是
;;;   (vt-- f32数组 1.0d0) → f32   但   (vt-- 1.0d0 f32数组) → f64
;;; **同一算子同一组操作数，只交换顺序就换 dtype** —— 这不是任何提升
;;; 规则的设计意图，而是「标量身份在传参途中丢失」。
;;;
;;; 约定：结果 dtype **只**由「张量 dtype 提升 + 弱标量种类」决定；
;;; 实现内部用 double 还是 float 计算，是另一件事（`%weak-float-dtype`
;;; 与「以 double 算」可以并存，见 vt-nextafter）。
;;; ------------------------------------------------------------------

(declaim (inline %weak-final-dtype))
(defun %weak-final-dtype (raw-a a raw-b b)
  "二元算子的结果 dtype。RAW-A / RAW-B 是**原始实参**（可能是 Lisp 标量），
   A / B 是各自 `ensure-vt` 之后的对象。

   参数必须成对传入，且 RAW 一定要是 ensure 之前的那个值 —— 这是
   §16.31.4「这个信息只能沿着原始实参传」的同一条教训：`vt-/` 曾因为
   只改了 dtype 判定、却仍把已 ensure 的 `(first all)` 传下去，导致
   `f32/2` 依旧升宽。"
  (%op-final-dtype (list (%scalar-kind raw-a) (%scalar-kind raw-b))
                   (list (vt-dtype a) (vt-dtype b))))

(declaim (inline %weak-float-dtype))
(defun %weak-float-dtype (raw-a a raw-b b)
  "同上，再套一层「数学函数恒出浮点」规则：`%weak-final-dtype` 给出
   float32 → 保持 float32；其余（float64 / 整型 / 布尔）→ float64。

   即 numpy 的「整型进 float64 出、float32 进 float32 出」，但宽度由
   **张量**决定、弱标量只贡献种类。缺了后半句就会写成
   「任一侧是 float64 标量就升宽」，那正是本次要修的病。"
  (let ((d (%weak-final-dtype raw-a a raw-b b)))
    (if (eq d :float32) :float32 :float64)))


(declaim (inline %weak-cast1))
(defun %weak-cast1 (x final-dtype others)
  "把「单元素且 dtype 与结果不同」的输入转成结果 dtype，其余原样返回。

   为什么需要：弱标量（NEP 50）在 ensure-vt 之后是**另一种 dtype 的 0 维张量**，
   于是 `%VT-INLINE*-FAST` 的 DMA 前置条件「全部输入与输出同元素类型」不成立，
   整个运算掉进 vt-map 的 funcall + 泛型 aref 兜底。实测 2M 元素：
     c64 数组 + complex128 标量   196 ms  →  5.8 ms（约 34×）
     f32 数组 + float64 标量       77 ms  →  同量级改善
   语义等价：循环本来就要按结果 dtype 写，单元素输入先转一次不改变结果，
   只是让类型检查通过。只处理 SIZE=1 的输入，绝不整体预转大数组。"
  (if (%weak-cast-needed-p x final-dtype others)
      (vt-astype x final-dtype)
      x))

(defun %weak-cast-inputs (inputs final-dtype)
  "对 INPUTS 逐个 %WEAK-CAST1；全部无需转换时原样返回（不 cons）。"
  (if (some (lambda (x) (%weak-cast-needed-p x final-dtype inputs)) inputs)
      (mapcar (lambda (x) (%weak-cast1 x final-dtype inputs)) inputs)
      inputs))

(declaim (inline %exact-elcast-p))
(defun %exact-elcast-p (value from-lt to-lt)
  "VALUE 从 FROM-LT 转到 TO-LT 是否**不改变值**。

   只走「范围更宽」一个方向：整数族内部、bool 的 0/1 → 任何数值类型都由
   `subtypep` 判；**single-float → double-float 必须显式列**（CL 的两种浮点
   互不包含，见下）；整数 → 浮点按尾数位数单独判（|v| ≤ 2^53 / 2^24）。
   反向（double → single）会把 0.1d0 舍成 0.1f0，把比较域从 double 挪到
   single —— 那是语义变更，不是对齐，这里一律不做。"
  (cond ((equal from-lt to-lt) t)
        ;; CL 里 SINGLE-FLOAT 与 DOUBLE-FLOAT 是**互不包含**的类型，
        ;; `subtypep` 对它们给 NIL —— 但 f32 → f64 恰恰永远精确，是这里
        ;; 最要紧的一条（f32 字面量 + f64 数组是全库最常见的写法）。
        ((and (equal from-lt 'single-float) (equal to-lt 'double-float)) t)
        ((and (equal from-lt '(complex single-float))
              (equal to-lt '(complex double-float))) t)
        ((subtypep from-lt to-lt)
         (if (integerp value) (typep value to-lt) t))
        ((and (equal to-lt 'double-float) (integerp value)
              (<= (abs value) (expt 2 53))) t)
        ((and (equal to-lt 'single-float) (integerp value)
              (<= (abs value) (expt 2 24))) t)
        (t nil)))

(defun %mask-align (a b)
  "把比较/判定内核的两个输入对齐到同一个物理元素类型（能无损对齐时）。

   为什么 `%WEAK-CAST1` 管不到这里：比较算子的结果 dtype 是 `:bool`，
   而 `%WEAK-CAST1` 的判据是「种类秩 源 ≤ 目标」；`:bool` 的秩是 -1，
   于是 f32 标量对 f64 数组永远对不齐。掩码内核按 `(in-lt, in-lt)` 成对派发，
   类型不齐就直接掉进 `vt-map` 的 funcall 兜底。实测 1M：
     `(vt-< f64数组 0.5)`   69 ms      ← 0.5 是单精度字面量
     `(vt-< f64数组 0.5d0)`  4.8 ms
   同一条式子只差一个字面量后缀，差 14 倍。

   只转 SIZE=1 的一方（广播标量转一次不改变任何结果），大数组绝不预转；
   两侧都是大数组而 dtype 不同时原样返回 —— 那需要整段提升，不在这一层。"
  (let ((ea (array-element-type (vt-data a)))
        (eb (array-element-type (vt-data b))))
    (cond
      ((equal ea eb) (values a b))
      ((and (= (vt-size a) 1) (%exact-elcast-p (vt-item a) ea eb))
       (values (vt-astype a (vt-dtype b)) b))
      ((and (= (vt-size b) 1) (%exact-elcast-p (vt-item b) eb ea))
       (values a (vt-astype b (vt-dtype a))))
      (t (values a b)))))

(defun %bool-wrap (fn n)
  "把用户函数包一层 `%bool-flag`，让 `:bool` 结果的每个元素在**写回之前**
   就收敛成 0/1（§17.10）。

   为什么不能等写回后再归一化：`:bool` 与 `:uint8` 共用 `(unsigned-byte 8)`
   存储，写回走 `%coerce-uint8` —— `0.5` 在这一步已被截断成 0，事后看数组
   只能看到 0，真值信息已经丢了。实测：`(vt-map (lambda (x) 0.5) bool数组)`
   在「先写后归一」下给 `False`，numpy 的 `astype(bool)` 给 `True`。

   N 是输入个数（`%vt-map-run` 的 `call-fn` 按 1..5 特化）；超出的走 &REST
   兜底，与 `call-fn` 的 `(apply fn vals)` 分支同构。用 `CASE` 而不是 `ECASE`：
   `ECASE` 里的 `T` 只是「匹配符号 T」这个普通键，不是默认子句 —— n≥6 会直接
   报 no key（`vt-map` 的 6 输入是合法的，`call-fn` 有 &REST 分支）。"
  (case n
    (1 (lambda (a) (%bool-flag (funcall fn a))))
    (2 (lambda (a b) (%bool-flag (funcall fn a b))))
    (3 (lambda (a b c) (%bool-flag (funcall fn a b c))))
    (4 (lambda (a b c d) (%bool-flag (funcall fn a b c d))))
    (5 (lambda (a b c d e) (%bool-flag (funcall fn a b c d e))))
    (t (lambda (&rest xs) (%bool-flag (apply fn xs))))))

(declaim (inline %real-part-of))
(defun %real-part-of (v)
  "复数 → 实部，其余原样。与 `VT-CAST` / `VT-ASTYPE` 的 §16.5 规则同源：
   目标为实数而值为复数时**取实部**（对标 numpy 的 ComplexWarning 语义，
   静默丢弃虚部）。"
  (if (complexp v) (realpart v) v))

(defun %real-wrap (fn n)
  "把用户函数包一层 `%REAL-PART-OF`，让复数结果在**写回之前**降成实数。

   存在理由：`%VT-MAP-RUN` 的写回是
   `(the double-float (coerce v 'double-float))`，对复数直接
   TYPE-ERROR: The value #C(1.0d0 2.0d0) is not of type REAL。
   于是 `(vt-map #'identity 复数张量 :dtype :float64)` 崩，
   而同一件事的另两个入口 `(vt-astype c :float64)` 与
   `(vt-cast #C(1 2) :float64)` 都正常返回实部 —— 三条同语义入口分叉。

   为什么不在写回处加 `(if (complexp v) …)`：`%VT-MAP-RUN` 内层
   `dotimes` 是全库最热的循环（2M 元素级），每元素多一次类型判断
   会摊到所有实数路径上。而「输入含复数、目标却是实数」是极冷的分支，
   包一层函数只在那种组合下发生，热路径一字未动。

   与 `%BOOL-WRAP` 的关系：`:bool` 目标不需要本包装 —— `%BOOL-FLAG`
   自己就把复数按「任一分量非零」收敛掉了（§17.1），而且那是**真值化**，
   与「取实部」是两条不同的规则。所以 `VT-MAP` 里两者互斥：先判 `:bool`。"
  (case n
    (1 (lambda (a) (%real-part-of (funcall fn a))))
    (2 (lambda (a b) (%real-part-of (funcall fn a b))))
    (3 (lambda (a b c) (%real-part-of (funcall fn a b c))))
    (4 (lambda (a b c d) (%real-part-of (funcall fn a b c d))))
    (5 (lambda (a b c d e) (%real-part-of (funcall fn a b c d e))))
    (t (lambda (&rest xs) (%real-part-of (apply fn xs))))))

(defun vt-map (fn &rest args)
  "高效逐元素映射：支持标量/列表/张量混合输入并自动广播。

   参数契约（§4）：
     fn       逐元素函数，接收 n 个标量、返回一个标量（语义基准路径）
     其余参数  任意个张量/标量/嵌套序列 + 可选 :dtype / :out
     :dtype   结果 dtype；缺省按输入提升规则
     :out     输出张量。硬契约：形状与广播结果**精确相等**、
              dtype 与结果**精确相等**、必须可写（非 stride-0 广播视图）。
              违反立即报错，不静默截断。
   别名语义：out 与任一输入共享底层存储且物理区间重叠时，
     先对重叠输入做快照，保证读-写顺序与 numpy 一致（如 x+x->x 与
     滑窗重叠场景）。"
  (declare (function fn) (optimize (speed 3) (safety 0)))
  (with-float-safe
    (multiple-value-bind (tensors dtype out) (parse-vt-op-args args)
      (when (null tensors)
	(error "vt-map 至少需要一个输入张量"))
      ;; H5：:dtype 与 :out 同时给出时先查一致性
      (vt-check-out-dtype-consistency "vt-map" dtype out)
      (let* ((inputs-1 (mapcar #'ensure-vt tensors))
             ;; 别名保护：重叠输入统一先快照（快路径与通用路径共用）
             (inputs (vt-out-snapshot out inputs-1))
             (out-shape (reduce #'vt-broadcast-shapes (mapcar #'vt-shape inputs)))
             ;; 结果 dtype 由「输入提升 + 显式 :dtype」决定，**不由 out 决定**；
             ;; out 的 dtype 必须与之精确相等（§4.2 H3 严格相等契约）。
             ;; 结果 dtype：张量之间走 VT-PROMOTE-TYPE，Lisp 标量按 NEP 50
             ;; 的「弱」规则并入（§3.2 末尾）。注意用 TENSORS（原始实参）
             ;; 判断谁是标量 —— INPUTS 已被 ensure-vt 抹掉这个信息。
             (final-dtype (or dtype
                              (%op-final-dtype (mapcar #'%scalar-kind tensors)
                                               (mapcar #'vt-dtype inputs))))
             ;; 硬契约：形状 + dtype + 可写（含只读广播视图）
             (res (if out
                      (vt-check-out out out-shape final-dtype :op-name "vt-map")
                      (make-vt out-shape 0 :dtype final-dtype))))
	(%vt-map-run (cond ((eq final-dtype :bool)
                            ;; 布尔目标：真值化（§17.1）。%BOOL-FLAG 自己吃复数。
                            (%bool-wrap fn (length inputs)))
                           ((and (null (vt-complex-dtype-p final-dtype))
                                 (some (lambda (x)
                                         (vt-complex-dtype-p (vt-dtype x)))
                                       inputs))
                            ;; 实数目标 + 任一复数输入 → 结果必须取实部（§16.5），
                            ;; 否则写回对复数直接 TYPE-ERROR（见 %REAL-WRAP）。
                            (%real-wrap fn (length inputs)))
                           (t fn))
                     (%weak-cast-inputs inputs final-dtype) res out-shape)
	res))))

(defun %vt-map-run (fn inputs res out-shape)
  (declare (list inputs out-shape)
	   (optimize (speed 3)))
  (let* ((n (length inputs))
         (res-data (vt-data res))
         (res-dtype (vt-dtype res))
         (res-strides-vec (coerce (vt-strides res) 'simple-vector))
         (dims (coerce out-shape 'simple-vector))
         (rank (length out-shape))
         (size (vt-shape-to-size out-shape))
         (in-datas (coerce (mapcar #'vt-data inputs) 'simple-vector))
         (in-offsets (coerce (mapcar #'vt-offset inputs) 'simple-vector))
         (in-sizes (coerce (mapcar #'vt-size inputs) 'simple-vector))
         (in-strides (coerce (mapcar (lambda (in)
                                       (coerce (vt-broadcast-strides
                                                (vt-shape in) out-shape (vt-strides in))
                                               'simple-vector))
                                     inputs)
                             'simple-vector))
         (contig (and (vt-contiguous-p res)
                      (every (lambda (in)
                               (or (= (vt-size in) 1)
                                   (and (equal (vt-shape in) out-shape)
                                        (vt-contiguous-p in))))
                             inputs)))
         (all-same (every (lambda (in) (eq (vt-dtype in) res-dtype)) inputs))
         (res-off (vt-offset res)))
    (declare (type simple-vector res-strides-vec dims in-datas in-offsets in-sizes in-strides)
             (type fixnum n rank size res-off))

    (labels ((gather (ptrs vals)
               (loop for k fixnum from 0 below n
                     do (setf (aref vals k) (aref (svref in-datas k) (aref ptrs k)))))
             (call-fn (vals)
               (case n
                 (1 (funcall fn (aref vals 0)))
                 (2 (funcall fn (aref vals 0) (aref vals 1)))
                 (3 (funcall fn (aref vals 0) (aref vals 1) (aref vals 2)))
                 (4 (funcall fn (aref vals 0) (aref vals 1) (aref vals 2) (aref vals 3)))
                 (5 (funcall fn (aref vals 0) (aref vals 1) (aref vals 2) (aref vals 3) (aref vals 4)))
                 (otherwise (apply fn (coerce vals 'list))))))
      (macrolet ((cast-to (lt form)
		   ;; 类型声明（性能）：6 种整数存储类型必须全部走 %coerce-*，
		   ;; 否则窄整型（int8/int16/uint8/uint16）落到 (truncate REAL)
		   ;; 的泛型路径，写回 specialized-array 前还要装箱。
		   (cond ((and (consp lt) (equal lt '(signed-byte 64)))
                          `(%coerce-int64 ,form))
                         ((and (consp lt) (equal lt '(signed-byte 32)))
                          `(%coerce-int32 ,form))
                         ((and (consp lt) (equal lt '(signed-byte 16)))
                          `(%coerce-int16 ,form))
                         ((and (consp lt) (equal lt '(signed-byte 8)))
                          `(%coerce-int8 ,form))
                         ((and (consp lt) (equal lt '(unsigned-byte 16)))
                          `(%coerce-uint16 ,form))
                         ((and (consp lt) (equal lt '(unsigned-byte 8)))
                          `(%coerce-uint8 ,form))
                         ((subtypep lt 'integer)
                          `(truncate ,form))
                         (t
                          `(the ,lt (coerce ,form ',lt)))))
                 ;; 快路径：连续 + 输入/输出同类型 + n=k（k=1..5）
                 ;; 展开后与原代码逐字等价，只是把 5 份重复合并
                 (same-k (lt k)
                   (let ((ds (loop for i below k collect (gensym "D")))
                         (ps (loop for i below k collect (gensym "P")))
                         (ss (loop for i below k collect (gensym "S"))))
                     `(let ((od (the (simple-array ,lt (*)) res-data))
                            ,@(loop for d in ds for i below k
                                    collect `(,d (the (simple-array ,lt (*))
                                                      (svref in-datas ,i))))
                            ,@(loop for p in ps for i below k
                                    collect `(,p (svref in-offsets ,i)))
                            ,@(loop for s in ss for i below k
                                    collect `(,s (if (= (svref in-sizes ,i) 1) 0 1)))
                            (op res-off))
                        (declare (type (simple-array ,lt (*)) od ,@ds)
                                 (type fixnum ,@ps ,@ss op))
                        (dotimes (i size)
                          (setf (aref od op)
                                (cast-to ,lt
                                         (funcall fn
                                                  ,@(loop for d in ds for p in ps
                                                          collect `(aref ,d ,p)))))
                          (incf op)
                          ,@(loop for p in ps for s in ss collect `(incf ,p ,s))))))
                 ;; 连续但类型不同 / n>5：保留 od + cast-to
                 (contig-any (lt)
                   `(let ((od (the (simple-array ,lt (*)) res-data))
                          (ptrs (copy-seq in-offsets))
                          (vals (make-array n))
                          (steps (coerce (loop for k below n
                                               collect (if (= (svref in-sizes k) 1) 0 1))
                                         'simple-vector))
                          (op res-off))
                      (declare (type (simple-array ,lt (*)) od)
                               (type simple-vector ptrs vals steps)
                               (type fixnum op))
                      (dotimes (i size)
                        (gather ptrs vals)
                        (setf (aref od op) (cast-to ,lt (call-fn vals)))
                        (incf op)
                        (loop for k fixnum below n do
                          (incf (aref ptrs k) (aref steps k))))))
                 ;; 非连续：保留 od + cast-to
                 (noncontig (lt)
                   `(let ((od (the (simple-array ,lt (*)) res-data))
                          (ptrs (copy-seq in-offsets))
                          (vals (make-array n))
                          (indices (make-array rank :element-type 'fixnum :initial-element 0))
                          (op res-off))
                      (declare (type (simple-array ,lt (*)) od)
                               (type simple-vector ptrs vals)
                               (type (simple-array fixnum (*)) indices)
                               (type fixnum op))
                      (dotimes (i size)
                        (gather ptrs vals)
                        (setf (aref od op) (cast-to ,lt (call-fn vals)))
                        (let ((d (1- rank)))
                          (loop
                            (when (< d 0) (return))
                            (incf (aref indices d))
                            (if (< (aref indices d) (svref dims d))
                                (progn (incf op (svref res-strides-vec d))
                                       (loop for k fixnum from 0 below n do
                                         (incf (aref ptrs k)
                                               (aref (svref in-strides k) d)))
                                       (return))
                                (progn (setf (aref indices d) 0)
                                       (decf op (* (svref res-strides-vec d)
                                                   (1- (svref dims d))))
                                       (loop for k fixnum from 0 below n do
                                         (decf (aref ptrs k)
                                               (* (aref (svref in-strides k) d)
                                                  (1- (svref dims d)))))
                                       (decf d))))))))
		 (gen (lt)
		   `(cond
		      ((and contig all-same (= n 1)) (same-k ,lt 1))
		      ((and contig all-same (= n 2)) (same-k ,lt 2))
		      ((and contig all-same (= n 3)) (same-k ,lt 3))
		      ((and contig all-same (= n 4)) (same-k ,lt 4))
		      ((and contig all-same (= n 5)) (same-k ,lt 5))
		      (contig (contig-any ,lt))
		      (t (noncontig ,lt))))
		 )
        ;; 结果缓冲区按**实际**元素类型 8 路派发（先前只枚举了 4 种物理存储
        ;; 类型，窄整型结果会掉进下面那个泛型 aref 兜底分支）。
        (cond ((equal (array-element-type res-data) 'double-float)     (gen double-float))
              ((equal (array-element-type res-data) 'single-float)     (gen single-float))
              ((equal (array-element-type res-data) '(signed-byte 64)) (gen (signed-byte 64)))
              ((equal (array-element-type res-data) '(signed-byte 32)) (gen (signed-byte 32)))
              ((equal (array-element-type res-data) '(signed-byte 16)) (gen (signed-byte 16)))
              ((equal (array-element-type res-data) '(signed-byte 8))  (gen (signed-byte 8)))
              ((equal (array-element-type res-data) '(unsigned-byte 16)) (gen (unsigned-byte 16)))
              ((equal (array-element-type res-data) '(unsigned-byte 8))  (gen (unsigned-byte 8)))
              (t
	       ;; 兜底：res 底层数组类型不在 8 种之内（防御性分支，正常不可达）。
               ;; 按 dtype 回绕后写入，避免溢出写入 specialized-array 崩溃
               (let ((ptrs (copy-seq in-offsets))
                     (vals (make-array n))
                     (indices (make-array rank :element-type 'fixnum :initial-element 0))
		     (conv (vt-cast-fun res-dtype))
                     (op res-off))
                 (declare (type simple-vector ptrs vals)
                          (type (simple-array fixnum (*)) indices)
                          (type fixnum op))
                 (dotimes (i size)
                   (gather ptrs vals)
		   (setf (aref res-data op) (funcall conv (call-fn vals)))
                   (let ((d (1- rank)))
                     (loop
                       (when (< d 0) (return))
                       (incf (aref indices d))
                       (if (< (aref indices d) (svref dims d))
                           (progn (incf op (svref res-strides-vec d))
                                  (loop for k fixnum from 0 below n do
                                    (incf (aref ptrs k)
                                          (aref (svref in-strides k) d)))
                                  (return))
                           (progn (setf (aref indices d) 0)
                                  (decf op (* (svref res-strides-vec d)
                                              (1- (svref dims d))))
                                  (loop for k fixnum from 0 below n do
                                    (decf (aref ptrs k)
                                          (* (aref (svref in-strides k) d)
                                             (1- (svref dims d)))))
                                  (decf d))))))))))
      res)))

;;; ------------------------------------------------------------------
;;; 二元特化（内部，供算术层使用）
;;; ------------------------------------------------------------------

(defun vt-binary (fn t1 t2 &key out dtype)
  "二元逐元素运算（内部入口，等价于两参数 vt-map）。"
  (declare (optimize (speed 3) (safety 0)))
  ;; APPLY 的最后一个实参必须是列表 —— 原先写作
  ;; (apply #'vt-map fn a b :out out :dtype dtype) 是非法的：末尾是 :DTYPE
  ;; 而不是列表，运行期报「关键字参数 :DTYPE 缺少对应的值」。直接普通调用即可。
  (vt-map fn (ensure-vt t1) (ensure-vt t2) :out out :dtype dtype))

;;; ------------------------------------------------------------------
;;; 编译期内联逐元素映射（对标原 vt-fast-map，消除 funcall 装箱）
;;; ------------------------------------------------------------------

(defmacro %cast-to (lt form &optional from-lt)
  ;; "内联类型转换：整数截断，浮点 coerce。"
  "内联类型转换：整数类型走安全 coerce/回绕，浮点 coerce。

   FROM-LT 是 FORM 的**静态**元素类型（只在宏展开期已知时才给）：
     · FROM-LT 为复数、LT 为实数/整数 → 先 REALPART（CONVENTIONS §16.5
       astype 语义：静默丢弃虚部）。这是唯一能同时满足「语义正确」与
       「无类型冲突 WARNING」的写法：直接 `(truncate <complex>)` 会让
       SBCL 报 COMPLEX vs REAL 断言冲突。
       用 REALPART 而不是运行期 `(if (complexp v) (realpart v) v)`：
         - REALPART 对**任何** number 都合法（实数原样返回），所以同一条
           分支里「算术内核返回复数」与「布尔内核（%cx-nan-flag 等）返回
           0/1 实数」两种情形都能覆盖；
         - 写成 COMPLEXP 分支反而会踩 SBCL 的派生类型检查：实参已被推出
           是复数时，else 分支（断言 REAL）不可达，编译器会对 init 形式
           报「Derived type … conflicting with its asserted type REAL」。
     · 其它情况 FORM 原样使用（LT 为复数时走 COERCE，实数目标仍是
       原来的 TRUNCATE/COERCE，**热路径零改动**）。

   类型声明（性能）：必须覆盖**全部 6 种**整数存储类型。此前只特化
   (signed-byte 64)/32，其余整数（int8/int16/uint8/uint16）落到
   `(truncate ,form)` —— 参数是 REAL 时 `truncate` 只能走 GENERIC-TRUNCATE，
   返回 INTEGER 后还要装箱才能写回 specialized-array。这是比较运算
   （结果 :int8 布尔掩码）比同类算术慢 20x 的根因。改为走
   dtype.lisp 里已声明返回类型的 %coerce-* 后，写回点可直接证出
   元素类型，bounds/范围检查与装箱一并消失。"
  (let ((form (if (and from-lt
                       (%cx-element-type-p from-lt)
                       (not (%cx-element-type-p lt)))
                  `(realpart ,form)
                  form)))
    (cond ((equal lt '(signed-byte 64))   `(%coerce-int64  ,form))
          ((equal lt '(signed-byte 32))   `(%coerce-int32  ,form))
          ((equal lt '(signed-byte 16))   `(%coerce-int16  ,form))
          ((equal lt '(signed-byte 8))    `(%coerce-int8   ,form))
          ((equal lt '(unsigned-byte 16)) `(%coerce-uint16 ,form))
          ((equal lt '(unsigned-byte 8))  `(%coerce-uint8  ,form))
          ((subtypep lt 'integer)         `(truncate ,form))
          ;; 复数目标：分量式构造，**不用 COERCE**。
          ;; SBCL 的 coerce 到 (complex T) 会退化成「先试着 coerce 成实数分量
          ;; 类型、再补虚部」的链式变换，实参类型是 (or cs cd) 时直接报
          ;;   Cannot coerce (OR (COMPLEX SINGLE-FLOAT) (COMPLEX DOUBLE-FLOAT))
          ;;   to DOUBLE-FLOAT
          ;; （冤枉 —— 复数→复数本来就该成功）。CONVENTIONS 允许位级等价改写，
          ;; 分量式写法语义完全相同（实数入参虚部补 +0.0，与 coerce 一致），
          ;; 且省掉一次泛型 coerce 的类型分派。
          ((consp lt)
           (let ((part (second lt))
                 (z (gensym "Z")))
             `(let ((,z ,form))
                (if (typep ,z '(complex ,part))
                    ,z
                    (complex (coerce (realpart ,z) ',part)
                             (coerce (imagpart ,z) ',part))))))
          (t                              `(coerce ,form ',lt)))))

(defmacro %inline1-loop (lt op a res)
  (declare (optimize (speed 3) (safety 0)))
  "一元内联循环（lt 为类型，op 为算子符号）。"
  `(let ((od (the (simple-array ,lt (*)) (vt-data ,res)))
         (d0 (the (simple-array ,lt (*)) (vt-data ,a)))
         (p0 (vt-offset ,a))
         (s0 (if (= (vt-size ,a) 1) 0 1))
         (op (vt-offset ,res)))
     (declare (type (simple-array ,lt (*)) od d0)
	      (type fixnum p0 s0 op))
     (loop for i fixnum from 0 below (vt-size ,res) do
       (setf (aref od op) (%cast-to ,lt (,op (aref d0 p0))))
       (incf op) (incf p0 s0))))

(defmacro %inline2-loop (lt op a b res)
  "二元内联循环（lt 为类型，op 为算子符号）。"
  (declare (optimize (speed 3) (safety 0)))
  `(let ((od (the (simple-array ,lt (*)) (vt-data ,res)))
         (d0 (the (simple-array ,lt (*)) (vt-data ,a)))
         (d1 (the (simple-array ,lt (*)) (vt-data ,b)))
         (p0 (vt-offset ,a)) (p1 (vt-offset ,b))
         (s0 (if (= (vt-size ,a) 1) 0 1))
         (s1 (if (= (vt-size ,b) 1) 0 1))
         (op (vt-offset ,res)))
     (declare (type (simple-array ,lt (*)) od d0 d1)
	      (type fixnum p0 p1 s0 s1 op))
     (loop for i fixnum from 0 below (vt-size ,res) do
       (setf (aref od op) (%cast-to ,lt (,op (aref d0 p0) (aref d1 p1))))
       (incf op) (incf p0 s0) (incf p1 s1))))

;;; ------------------------------------------------------------------
;;; 非连续 + 广播内联路径
;;; 与 %inline1/2-loop 的区别：用 strides 遍历，支持非连续/广播输入
;;; 与 vt-map noncontig 的区别：op 是宏展开的符号，无 funcall 装箱
;;; ------------------------------------------------------------------

(defmacro %inline1-strided (lt op a res)
  "一元 strides 遍历（内联 op）。支持任意 strides：输入按广播规则取 stride（长度 1 的轴 stride=0 虚拟重复读），
  结果张量 RES 按其自身 strides 逐元素写入——连续与非连续 RES 均正确，连续 RES 仅因访存局部性而更快。
  优化路径与通用路径（vt-map）的输出必须逐位相同；连续性只影响选路，绝不影响正确性。

  遍历形态：**末轴单独成环，只有外层轴走 odometer**。
  纯 odometer（每个元素一次 `(aref idx d)` + 三次 `svref` + 三次指针回卷）
  在二元版本上实测 1M 元素 6.1ms —— 落点元素本身只要 ~1ns，其余全是
  坐标维护。一元版本同样受益，只是没有 run 级向量内核（只有 `-`/`abs`/`sqrt`
  有向量算子，占比低）。
  末轴提到独立循环后，odometer 迭代次数从 size 降到 size/d[末轴]，
  内层只剩三次指针递增；`safety 0` 再删掉每条 aref 的边界比较。
  末轴 stride 为 0（该轴广播）时内层退化为「重复读同一元素写一行」，
  与逐元素形式等价。"
  `(let* ((od (the (simple-array ,lt (*)) (vt-data ,res)))
          (d0 (the (simple-array ,lt (*)) (vt-data ,a)))
          (rs (coerce (vt-strides ,res) 'simple-vector))
          (s0 (coerce (vt-broadcast-strides
                       (vt-shape ,a) (vt-shape ,res) (vt-strides ,a))
                      'simple-vector))
          (dims (coerce (vt-shape ,res) 'simple-vector))
          (rank (length dims))
          (p0 (vt-offset ,a))
          (op (vt-offset ,res)))
     (declare (type (simple-array ,lt (*)) od d0)
              (type simple-vector rs s0 dims)
              (type fixnum rank p0 op))
     (if (= rank 0)
         (setf (aref od op) (%cast-to ,lt (,op (aref d0 p0))))
         (unless (= (the fixnum (vt-size ,res)) 0) ; 0-size 结果（如 (0) op (1) 广播）直接跳过，禁止先读后进
           (let* ((last (the fixnum (1- rank)))
                  (n-in (the fixnum (svref dims last)))
                  (rs-i (the fixnum (svref rs last)))
                  (s0-i (the fixnum (svref s0 last)))
                  ;; 外层只有 LAST 个轴；rank=1 时 odometer 一次都不跑
                  (idx (make-array (max last 1) :element-type 'fixnum
                                                  :initial-element 0)))
             (declare (type fixnum last n-in rs-i s0-i)
                      (type (simple-array fixnum (*)) idx)
                      (dynamic-extent idx))
             (locally (declare (optimize (speed 3) (safety 0)))
               (block outer
                 (loop
                   (let ((q op) (a0 p0))
                     (declare (type fixnum q a0))
                     (dotimes (i n-in)
                       (setf (aref od q) (%cast-to ,lt (,op (aref d0 a0))))
                       (incf q rs-i)
                       (incf a0 s0-i)))
                   (let ((d (the fixnum (1- last))))
                     (loop
                       (when (< d 0) (return-from outer))
                       (incf (aref idx d))
                       (incf p0 (the fixnum (svref s0 d)))
                       (incf op (the fixnum (svref rs d)))
                       (when (< (aref idx d) (the fixnum (svref dims d))) (return))
                       (let ((dim (the fixnum (svref dims d))))
                         (decf p0 (* dim (the fixnum (svref s0 d))))
                         (decf op (* dim (the fixnum (svref rs d))))
                         (setf (aref idx d) 0)
                         (decf d))))))))))))

(defmacro %inline2-strided (lt op a b res)
  "二元 strides 遍历（内联 op）。支持任意 strides：两个输入按广播规则取 stride（长度 1 的轴 stride=0），
  结果张量 RES 按其自身 strides 逐元素写入——连续与非连续 RES 均正确，连续 RES 仅因访存局部性而更快。
  优化路径与通用路径（vt-map）的输出必须逐位相同；连续性只影响选路，绝不影响正确性。

  遍历形态同 `%INLINE1-STRIDED`：末轴独立成环、只有外层走 odometer。
  逐元素独立，故把末轴提出来不改变任何一次运算的求值顺序。"
  `(let* ((od (the (simple-array ,lt (*)) (vt-data ,res)))
          (d0 (the (simple-array ,lt (*)) (vt-data ,a)))
          (d1 (the (simple-array ,lt (*)) (vt-data ,b)))
          (rs (coerce (vt-strides ,res) 'simple-vector))
          (s0 (coerce (vt-broadcast-strides
                       (vt-shape ,a) (vt-shape ,res) (vt-strides ,a))
                      'simple-vector))
          (s1 (coerce (vt-broadcast-strides
                       (vt-shape ,b) (vt-shape ,res) (vt-strides ,b))
                      'simple-vector))
          (dims (coerce (vt-shape ,res) 'simple-vector))
          (rank (length dims))
          (p0 (vt-offset ,a)) (p1 (vt-offset ,b))
          (op (vt-offset ,res)))
     (declare (type (simple-array ,lt (*)) od d0 d1)
              (type simple-vector rs s0 s1 dims)
              (type fixnum rank p0 p1 op))
     (if (= rank 0)
         (setf (aref od op) (%cast-to ,lt (,op (aref d0 p0) (aref d1 p1))))
         (unless (= (the fixnum (vt-size ,res)) 0) ; 0-size 结果（如 (0) op (1) 广播）直接跳过
           (let* ((last (the fixnum (1- rank)))
                  (n-in (the fixnum (svref dims last)))
                  (rs-i (the fixnum (svref rs last)))
                  (s0-i (the fixnum (svref s0 last)))
                  (s1-i (the fixnum (svref s1 last)))
                  (idx (make-array (max last 1) :element-type 'fixnum
                                                  :initial-element 0)))
             (declare (type fixnum last n-in rs-i s0-i s1-i)
                      (type (simple-array fixnum (*)) idx)
                      (dynamic-extent idx))
             (locally (declare (optimize (speed 3) (safety 0)))
               (block outer
                 (loop
                   (let* ((q op) (a0 p0) (a1 p1)
                          ;; 内层三方 stride 都是 1 ⇒ 这一段与连续情形成同构，
                          ;; 整段交给 run 级向量内核（每行一次调用）；
                          ;; 否则走标量内层环。判据是循环不变量，提到 run 外。
                          ;; 类型/算子的白名单在**宏展开期**判定（lt 与 op 都是
                          ;; 字面量），不支持的组合连这个分支都不生成。
                          (simd-p (and ,(if (and (member lt '(double-float single-float))
                                                 (member op '(+ - * / %sq-diff-df %sq-diff-sf)))
                                            t nil)
                                       *simd-ew2-run-fn*
                                       (>= n-in +simd-run-min+)
                                       (= rs-i 1) (= s0-i 1) (= s1-i 1))))
                     (declare (type fixnum q a0 a1))
                     ;; `unless` 而非 `if`：钩子返回 NIL 时必须仍然写满这一行
                     ;; （铁律 2 —— 快路径失败回退，绝不能「什么都没写」）。
                     (unless (and simd-p
                                  (funcall *simd-ew2-run-fn* ',op ',lt
                                           n-in d0 d1 od a0 a1 q))
                       (dotimes (i n-in)
                         (setf (aref od q)
                               (%cast-to ,lt (,op (aref d0 a0) (aref d1 a1))))
                         (incf q rs-i)
                         (incf a0 s0-i)
                         (incf a1 s1-i))))
                   (let ((d (the fixnum (1- last))))
                     (loop
                       (when (< d 0) (return-from outer))
                       (incf (aref idx d))
                       (incf p0 (the fixnum (svref s0 d)))
                       (incf p1 (the fixnum (svref s1 d)))
                       (incf op (the fixnum (svref rs d)))
                       (when (< (aref idx d) (the fixnum (svref dims d))) (return))
                       (let ((dim (the fixnum (svref dims d))))
                         (decf p0 (* dim (the fixnum (svref s0 d))))
                         (decf p1 (* dim (the fixnum (svref s1 d))))
                         (decf op (* dim (the fixnum (svref rs d))))
                         (setf (aref idx d) 0)
                         (decf d))))))))))))

(defmacro %inline3-loop (lt op a b c res)
  "三元连续内联循环。"
  `(let ((od (the (simple-array ,lt (*)) (vt-data ,res)))
         (d0 (the (simple-array ,lt (*)) (vt-data ,a)))
         (d1 (the (simple-array ,lt (*)) (vt-data ,b)))
         (d2 (the (simple-array ,lt (*)) (vt-data ,c)))
         (p0 (vt-offset ,a)) (p1 (vt-offset ,b)) (p2 (vt-offset ,c))
         (s0 (if (= (vt-size ,a) 1) 0 1))
         (s1 (if (= (vt-size ,b) 1) 0 1))
         (s2 (if (= (vt-size ,c) 1) 0 1))
         (op (vt-offset ,res)))
     (declare (type (simple-array ,lt (*)) od d0 d1 d2)
              (type fixnum p0 p1 p2 s0 s1 s2 op))
     (loop for i fixnum from 0 below (vt-size ,res) do
       (setf (aref od op)
             (%cast-to ,lt (,op (aref d0 p0) (aref d1 p1) (aref d2 p2))))
       (incf op) (incf p0 s0) (incf p1 s1) (incf p2 s2))))

(defmacro %inline3-strided (lt op a b c res)
  ;; 三元 strides 遍历：同 %inline1/2-strided，支持任意 strides（含非连续 RES）。
  "三元 strides 遍历。"
  `(let* ((od (the (simple-array ,lt (*)) (vt-data ,res)))
          (d0 (the (simple-array ,lt (*)) (vt-data ,a)))
          (d1 (the (simple-array ,lt (*)) (vt-data ,b)))
          (d2 (the (simple-array ,lt (*)) (vt-data ,c)))
          (rs (coerce (vt-strides ,res) 'simple-vector))
          (s0 (coerce (vt-broadcast-strides
                       (vt-shape ,a) (vt-shape ,res) (vt-strides ,a))
                      'simple-vector))
          (s1 (coerce (vt-broadcast-strides
                       (vt-shape ,b) (vt-shape ,res) (vt-strides ,b))
                      'simple-vector))
          (s2 (coerce (vt-broadcast-strides
                       (vt-shape ,c) (vt-shape ,res) (vt-strides ,c))
                      'simple-vector))
          (dims (coerce (vt-shape ,res) 'simple-vector))
          (rank (length dims))
          (p0 (vt-offset ,a)) (p1 (vt-offset ,b)) (p2 (vt-offset ,c))
          (op (vt-offset ,res)))
     (declare (type (simple-array ,lt (*)) od d0 d1 d2)
              (type simple-vector rs s0 s1 s2 dims)
              (type fixnum rank p0 p1 p2 op))
     (if (= rank 0)
         (setf (aref od op)
               (%cast-to ,lt (,op (aref d0 p0) (aref d1 p1) (aref d2 p2))))
         (unless (= (the fixnum (vt-size ,res)) 0) ; 0-size 结果直接跳过
           (let ((idx (make-array rank :element-type 'fixnum :initial-element 0)))
           (declare (type (simple-array fixnum (*)) idx))
           (block outer
             (loop
               (setf (aref od op)
                     (%cast-to ,lt (,op (aref d0 p0) (aref d1 p1) (aref d2 p2))))
               (let ((d (1- rank)))
                 (loop
                   (incf (aref idx d))
                   (incf p0 (svref s0 d))
                   (incf p1 (svref s1 d))
                   (incf p2 (svref s2 d))
                   (incf op (svref rs d))
                   (when (< (aref idx d) (svref dims d)) (return))
                   (let ((dim (svref dims d)))
                     (decf p0 (* dim (svref s0 d)))
                     (decf p1 (* dim (svref s1 d)))
                     (decf p2 (* dim (svref s2 d)))
                     (decf op (* dim (svref rs d)))
                     (setf (aref idx d) 0)
                     (decf d)
                     (when (< d 0) (return-from outer))))))))))))

;;; ==================================================================
;;; 元素类型派发表（编译期）
;;;
;;; 全部 8 种逻辑 dtype 的物理元素类型。这是「声明驱动」优化的中枢：
;;; 只有把 (the (simple-array <lt> (*)) ...) 真正落到每个数组变量上，
;;; SBCL 才会生成特化的 AREF 而不是泛型路径（实测泛型路径慢 20x）。
;;; 此前只列举了 4 种物理存储类型，凡是结果 dtype 为
;;; int8/int16/uint8/uint16 的运算（比较运算的布尔掩码、布尔逻辑、
;;; isnan/isfinite 族）都会掉到最后那个 (t ...) 分支回到 vt-map。
;;; ==================================================================

(defmacro %vt-inline1-strided-fast (op a res)
  "一元非连续/广播快路径（实数 4 路 + 复数 2 路派发，内联 op）。"
  (let ((rd (gensym "RD")))
    `(let ((,rd (vt-data ,res)))
       (cond ,@(%elem-type-cond-strided rd '%inline1-strided (list op a res))
             (t (vt-map (function ,op) ,a :out ,res :dtype (vt-dtype ,res)))))))

(defmacro %vt-inline2-strided-fast (op a b res)
  "二元非连续/广播快路径（实数 4 路 + 复数 2 路派发，内联 op）。"
  (let ((rd (gensym "RD")))
    `(let ((,rd (vt-data ,res)))
       (cond ,@(%elem-type-cond-strided rd '%inline2-strided (list op a b res))
             (t (vt-map (function ,op) ,a ,b :out ,res :dtype (vt-dtype ,res)))))))

(defmacro %vt-inline3-fast (op a b c res)
  "三元连续快路径（实数 8 路 + 复数 2 路派发，内联 op）。"
  (let ((rd (gensym "RD")))
    `(let ((,rd (vt-data ,res)))
       (cond ,@(%elem-type-cond rd '%inline3-loop (list op a b c res))
             (t (vt-map (function ,op) ,a ,b ,c :out ,res :dtype (vt-dtype ,res)))))))

(defmacro %vt-inline3-strided-fast (op a b c res)
  "三元非连续/广播快路径（实数 4 路 + 复数 2 路派发，内联 op）。"
  (let ((rd (gensym "RD")))
    `(let ((,rd (vt-data ,res)))
       (cond ,@(%elem-type-cond-strided rd '%inline3-strided (list op a b c res))
             (t (vt-map (function ,op) ,a ,b ,c :out ,res :dtype (vt-dtype ,res)))))))

(defmacro %vt-inline1-fast (op a res)
  "一元连续快路径（SIMD → 实数 8 路 + 复数 2 路派发，内联 op）。

   SIMD 钩子排在派发表之前：它只接管「连续 + f64/f32 + 算子属 + - * / abs
   sqrt」，其余返回 NIL 后继续走下面的标量内联循环 —— 两条路的单个元素
   表达式相同，故结果逐位相同。"
  (let ((rd (gensym "RD")))
    `(let ((,rd (vt-data ,res)))
       (or (and *simd-ew1-fn* (funcall *simd-ew1-fn* ',op ,a ,res))
           (cond ,@(%elem-type-cond rd '%inline1-loop (list op a res))
                 (t (vt-map (function ,op) ,a :out ,res :dtype (vt-dtype ,res))))))))

(defmacro %vt-inline2-fast (op a b res)
  "二元连续快路径（实数 8 路 + 复数 2 路派发，内联 op）。

   SIMD 钩子由 `vt-fast-map` 在**进入本宏之前**尝试：它还要覆盖 :row 形态，
   而本宏的前置条件要求「输入与结果同形」。这里不再重复。"
  (let ((rd (gensym "RD")))
    `(let ((,rd (vt-data ,res)))
       (cond ,@(%elem-type-cond rd '%inline2-loop (list op a b res))
             (t (vt-map (function ,op) ,a ,b :out ,res :dtype (vt-dtype ,res)))))))

;;; ==================================================================
;;; 三元选择快路径：int8 掩码 + 同类型的两个数据张量
;;;
;;; 为什么必须单列：`vt-where` 是三元选择，`%vt-inline3-fast` 的前置条件是
;;; 「三个输入与结果的元素类型全同」—— 而掩码恒为 :int8、数据是 float64 /
;;; complex128，永远进不去，只能退回 `vt-map` 的闭包路径
;;; （每元素一次 funcall + 一次 `vt-cast`）：1M complex128 实测 32ms，
;;; 特化后 4ms。`vt-nansum` / `vt-nanmean` / `vt-nanvar` 全建在它上面，
;;; 收益直接传导。
;;; ==================================================================

(defmacro %select-loop (lt ml a b c res)
  "RES[i] = A[i] ≠ 0 ? B[i] : C[i]。A 为 ML 掩码（(signed-byte 8) 或
   (unsigned-byte 8)，后者即 :bool / :uint8），B/C/RES 同类型 LT
   （实数或复数）。支持长度 1 的广播输入（stride 取 0）。"
  `(let ((od (the (simple-array ,lt (*)) (vt-data ,res)))
         (m  (the (simple-array ,ml (*)) (vt-data ,a)))
         (d1 (the (simple-array ,lt (*)) (vt-data ,b)))
         (d2 (the (simple-array ,lt (*)) (vt-data ,c)))
         (p0 (vt-offset ,a)) (p1 (vt-offset ,b)) (p2 (vt-offset ,c))
         (s0 (if (= (vt-size ,a) 1) 0 1))
         (s1 (if (= (vt-size ,b) 1) 0 1))
         (s2 (if (= (vt-size ,c) 1) 0 1))
         (op (vt-offset ,res))
         (n (the fixnum (vt-size ,res))))
     (declare (type (simple-array ,lt (*)) od d1 d2)
              (type (simple-array ,ml (*)) m)
              (type fixnum p0 p1 p2 s0 s1 s2 op n))
     (dotimes (i n)
       (declare (type fixnum i))
       (setf (aref od op)
             (if (/= (aref m p0) 0) (aref d1 p1) (aref d2 p2)))
       (incf op) (incf p0 s0) (incf p1 s1) (incf p2 s2))))

(defun %select-fast (mask x y res)
  "掩码三元选择的内联内核（按 RES 的元素类型分派）。
   前置条件由调用方保证：三输入已可广播到 RES 的形状、且 x/y/RES 同 dtype。
   返回 T 表示已写入 RES；NIL 表示不支持（调用方退回 vt-map）。

   掩码接受两种物理类型：`(signed-byte 8)`（历史 :int8 掩码）与
   `(unsigned-byte 8)`（`:bool` / `:uint8`）。`vt-isnan` 之类返回 :bool 后，
   若这里只认 sb8，`vt-where` 会静默掉进 vt-map 的闭包路径（正确但慢 ~8x）。"
  (let ((mlt (array-element-type (vt-data mask))))
    (when (and (member mlt '((signed-byte 8) (unsigned-byte 8)) :test #'equal)
               (equal (array-element-type (vt-data x))
                      (array-element-type (vt-data res)))
               (equal (array-element-type (vt-data y))
                      (array-element-type (vt-data res))))
      (let ((lt (array-element-type (vt-data res))))
        (macrolet ((gen (mlt)
                     `(cond
                        ,@(loop for l in '(double-float single-float
                                           (signed-byte 64) (signed-byte 32)
                                           (signed-byte 16) (signed-byte 8)
                                           (unsigned-byte 16) (unsigned-byte 8)
                                           (complex double-float) (complex single-float))
                                collect `((equal lt ',l)
                                          (%select-loop ,l ,mlt mask x y res) t))
                        (t nil))))
          (if (equal mlt '(signed-byte 8))
              (gen (signed-byte 8))
              (gen (unsigned-byte 8))))))))

;;; ==================================================================
;;; 混合类型快路径：窄整型输出（布尔掩码）
;;;
;;; 为什么必须单独一组：`%vt-inline*-fast` 的前置条件是
;;; 「全部输入与输出的元素类型相同」（dtype-check），而比较/判定类函数
;;; 天然是 float64/int64 进、int8 出 —— 永远进不去那条路，只能回退
;;; vt-map 的 funcall + 泛型 aref。实测该回退在 1M float64 上
;;; vt-< 达 51ms、vt-isclose 达 445ms（比 numpy 慢 270x）。
;;;
;;; 本组把「输入类型」与「输出类型」两组类型声明并置，读写两端同时特化；
;;; 矩阵限制在真实会出现的组合（4 种数据源 × 4 种窄输出 = 16 格），
;;; 避免 8×8 全展开把编译期代码量放大数十倍。
;;; 无法命中时仍回退 vt-map，语义不变（铁律 2）。
;;; ==================================================================

(defmacro %mask1-loop (out-lt in-lt op a res &key bool)
  "窄整型输出的一元连续内联循环：读 IN-LT → 算 OP → 按 OUT-LT 写回。

   BOOL 语义见 `%mask2-loop`。"
  (let ((writer (if bool
                    `(%bool-flag (,op (aref d0 p0)))
                    `(%cast-to ,out-lt (,op (aref d0 p0)) ,in-lt))))
    `(let ((od (the (simple-array ,out-lt (*)) (vt-data ,res)))
           (d0 (the (simple-array ,in-lt (*)) (vt-data ,a)))
           (p0 (vt-offset ,a))
           (s0 (if (= (vt-size ,a) 1) 0 1))
           (n (the fixnum (vt-size ,res)))
           (op (vt-offset ,res)))
       (declare (type (simple-array ,out-lt (*)) od)
                (type (simple-array ,in-lt (*)) d0)
                (type fixnum p0 s0 n op))
       (dotimes (i n)
         (declare (type fixnum i))
         (setf (aref od op) ,writer)
         (incf op) (incf p0 s0)))))

(defmacro %mask2-loop (out-lt in-lt op a b res &key bool)
  "窄整型输出的二元连续内联循环。

   BOOL 为真时按**布尔真理值**写回（`%bool-flag`：非零 → 1，NaN → 1，
   −0.0 → 0），而不是 `%cast-to` 的截断。两者的区别只在「算子结果不是 0/1」
   时显现：`(vt-abs x :dtype :bool)` 的 0.84 截断得 0、真值化得 1，而
   `vt-map` 走的是真值化 —— 布尔结果必须与它逐位相同。"
  (let ((writer (if bool
                    `(%bool-flag (,op (aref d0 p0) (aref d1 p1)))
                    `(%cast-to ,out-lt (,op (aref d0 p0) (aref d1 p1)) ,in-lt))))
    `(let ((od (the (simple-array ,out-lt (*)) (vt-data ,res)))
           (d0 (the (simple-array ,in-lt (*)) (vt-data ,a)))
           (d1 (the (simple-array ,in-lt (*)) (vt-data ,b)))
           (p0 (vt-offset ,a)) (p1 (vt-offset ,b))
           (s0 (if (= (vt-size ,a) 1) 0 1))
           (s1 (if (= (vt-size ,b) 1) 0 1))
           (n (the fixnum (vt-size ,res)))
           (op (vt-offset ,res)))
       (declare (type (simple-array ,out-lt (*)) od)
                (type (simple-array ,in-lt (*)) d0 d1)
                (type fixnum p0 p1 s0 s1 n op))
       (dotimes (i n)
         (declare (type fixnum i))
         (setf (aref od op) ,writer)
         (incf op) (incf p0 s0) (incf p1 s1)))))

(defmacro %mask2-strided (out-lt in-lt op a b res &key bool)
  "窄整型输出 + 任意 strides（含广播）的二元内联循环。"
  (let ((writer (if bool
                    `(%bool-flag (,op (aref d0 p0) (aref d1 p1)))
                    `(%cast-to ,out-lt (,op (aref d0 p0) (aref d1 p1)) ,in-lt))))
    `(let* ((od (the (simple-array ,out-lt (*)) (vt-data ,res)))
          (d0 (the (simple-array ,in-lt (*)) (vt-data ,a)))
          (d1 (the (simple-array ,in-lt (*)) (vt-data ,b)))
          (rs (coerce (vt-strides ,res) 'simple-vector))
          (s0 (coerce (vt-broadcast-strides
                       (vt-shape ,a) (vt-shape ,res) (vt-strides ,a))
                      'simple-vector))
          (s1 (coerce (vt-broadcast-strides
                       (vt-shape ,b) (vt-shape ,res) (vt-strides ,b))
                      'simple-vector))
          (dims (coerce (vt-shape ,res) 'simple-vector))
          (rank (the fixnum (length dims)))
          (p0 (vt-offset ,a)) (p1 (vt-offset ,b))
          (op (vt-offset ,res)))
     (declare (type (simple-array ,out-lt (*)) od)
              (type (simple-array ,in-lt (*)) d0 d1)
              (type simple-vector rs s0 s1 dims)
              (type fixnum rank p0 p1 op))
     (if (= rank 0)
         (setf (aref od op) ,writer)
         (unless (= (the fixnum (vt-size ,res)) 0)
           (let ((idx (make-array rank :element-type 'fixnum :initial-element 0)))
             (declare (type (simple-array fixnum (*)) idx))
             (block outer
               (loop
                 (setf (aref od op) ,writer)
                 (let ((d (1- rank)))
                   (declare (type fixnum d))
                   (loop
                     (incf (aref idx d))
                     (incf p0 (svref s0 d))
                     (incf p1 (svref s1 d))
                     (incf op (svref rs d))
                     (when (< (aref idx d) (svref dims d)) (return))
                     (let ((dim (svref dims d)))
                       (decf p0 (* dim (svref s0 d)))
                       (decf p1 (* dim (svref s1 d)))
                       (decf op (* dim (svref rs d)))
                       (setf (aref idx d) 0)
                       (decf d)
                       (when (< d 0) (return-from outer)))))))))))))

(defmacro %vt-mask1-fast (op a res &key bool)
  "一元「窄整型输出」快路径（4 种实数输入 + 2 种复数输入）。

   BOOL 为真表示结果 dtype 是 `:bool`（物理同为 ub8），写回走真值化。"
  (let ((rd (gensym "RD")) (ea (gensym "EA")))
    `(let* ((,rd (vt-data ,res))
            (,ea (array-element-type (vt-data ,a))))
       (cond
         ,@(loop for olt in +vt-mask-out-types+
                 nconc (loop for ilt in (append (unless (%cx-only-op-p op)
                                                  +vt-mask-in-types+)
                                                (when (%cx-inline-op-p op 1)
                                                  +cx-elem-types+))
                             collect
                             `((and (equal (array-element-type ,rd) ',olt)
                                    (equal ,ea ',ilt))
                               (%mask1-loop ,olt ,ilt ,op ,a ,res :bool ,bool))))
         (t (vt-map (function ,op) ,a :out ,res :dtype (vt-dtype ,res)))))))

(defmacro %vt-mask2-fast (op a b res &key bool)
  "二元「窄整型输出」连续快路径（4 种实数输入 + 2 种复数输入）。

   MA / MB 是 `%MASK-ALIGN` 之后的输入：比较算子的结果 dtype 是 `:bool`，
   `%WEAK-CAST1` 按种类秩判定，浮点标量与浮点数组永远对不齐，
   于是「两个输入同一元素类型」这条派发前提不成立 —— 必须在这里先对齐。"
  (let ((ra (gensym "MA")) (rb (gensym "MB"))
        (rd (gensym "RD")) (ea (gensym "EA")) (eb (gensym "EB")))
    `(multiple-value-bind (,ra ,rb) (%mask-align ,a ,b)
       (let* ((,rd (vt-data ,res))
              (,ea (array-element-type (vt-data ,ra)))
              (,eb (array-element-type (vt-data ,rb))))
         (cond
           ,@(loop for olt in +vt-mask-out-types+
                   nconc (loop for ilt in (append (unless (%cx-only-op-p op)
                                                    +vt-mask-in-types+)
                                                  (when (%cx-inline-op-p op 2)
                                                    +cx-elem-types+))
                               collect
                               `((and (equal (array-element-type ,rd) ',olt)
                                      (equal ,ea ',ilt)
                                      (equal ,eb ',ilt))
                                 (%mask2-loop ,olt ,ilt ,op ,ra ,rb ,res :bool ,bool))))
           (t (vt-map (function ,op) ,a ,b :out ,res :dtype (vt-dtype ,res))))))))

(defmacro %vt-mask2-strided-fast (op a b res &key bool)
  "二元「窄整型输出」+ 非连续/广播快路径（4 种实数输入 + 2 种复数输入）。
   输入对齐同 `%VT-MASK2-FAST`。"
  (let ((ra (gensym "MA")) (rb (gensym "MB"))
        (rd (gensym "RD")) (ea (gensym "EA")) (eb (gensym "EB")))
    `(multiple-value-bind (,ra ,rb) (%mask-align ,a ,b)
       (let* ((,rd (vt-data ,res))
              (,ea (array-element-type (vt-data ,ra)))
              (,eb (array-element-type (vt-data ,rb))))
         (cond
           ,@(loop for olt in +vt-mask-out-types+
                   nconc (loop for ilt in (append (unless (%cx-only-op-p op)
                                                    +vt-mask-in-types+)
                                                  (when (%cx-inline-op-p op 2)
                                                    +cx-elem-types+))
                               collect
                               `((and (equal (array-element-type ,rd) ',olt)
                                      (equal ,ea ',ilt)
                                      (equal ,eb ',ilt))
                                 (%mask2-strided ,olt ,ilt ,op ,ra ,rb ,res :bool ,bool))))
           (t (vt-map (function ,op) ,a ,b :out ,res :dtype (vt-dtype ,res))))))))

(defmacro vt-fast-map (fn &rest args)
  "编译期内联已知算子的逐元素映射（一元/二元/三元）。
   优先走内联路径，任何维度/连续性组合都有对应快路径；
   仅在 dtype 不匹配或参数个数 > 3 时回退到 vt-map。

   参数契约：与 vt-map 完全一致（§4），校验逻辑统一委托给
   vt-check-out / vt-out-snapshot / vt-check-out-dtype-consistency，
   本宏内**不再**自行拼装检查（避免多份实现漂移）。"
  (declare (optimize (speed 3) (safety 0)))
  (let ((op (and (consp fn)
                 (eq (car fn) 'function)
                 (symbolp (cadr fn))
                 (cadr fn))))
    (if (null op)
        `(apply #'vt-map ,fn (list ,@args))
        (multiple-value-bind (tensors dtype out)         
            (parse-vt-op-args args)
          (declare (list tensors))
          (let* ((n (length tensors))
                 (tvs (loop repeat n collect (gensym "TV")))
                 ;; 原始实参：用来判断「是不是弱标量」（ensure-vt 之后就没这信息了）
                 (raws (loop repeat n collect (gensym "RAW"))))
            (if (not (or (= n 1) (= n 2) (= n 3)))
                ;; APPLY 需要单一列表实参；,@args 展开成若干形式（含关键字对）
                ;; 时原写法非法，落回这里就报「参数解析错误」。
                `(apply #'vt-map ,fn (list ,@args))
                `(with-float-safe                                 
                   (let* (,@(loop for ra in raws for tf in tensors
                                  collect `(,ra ,tf))
                          ,@(loop for tv in tvs for ra in raws
                                  collect `(,tv (ensure-vt ,ra))))
                     ;; H5：:dtype 与 :out 冲突（统一入口）
                     (vt-check-out-dtype-consistency "vt-fast-map" ,dtype ,out)
                     (let* ((out-shape (reduce #'vt-broadcast-shapes
                                               (mapcar #'vt-shape (list ,@tvs))))
                            ;; 结果 dtype 一律由「输入提升 + 显式 :dtype」决定，
                            ;; **不由 out 决定**。这样 out 的 dtype 必须精确匹配，
                            ;; 杜绝 float64 结果静默降精度写入 float32 out
                            ;; （§4.2 H3「严格相等」契约）。
                            (final-dtype (or ,dtype
                                             (%op-final-dtype
                                              (list ,@(loop for ra in raws
                                                            collect `(%scalar-kind ,ra)))
                                              (list ,@(loop for tv in tvs
                                                            collect `(vt-dtype ,tv))))))
                            ;; 单元素输入预转成结果 dtype（见 %WEAK-CAST1）：
                            ;; let* 允许同名重绑，下面的 RES 与派发都看到新值。
                            ,@(loop for tv in tvs
                                    collect `(,tv (%weak-cast1 ,tv final-dtype
                                                               (list ,@tvs))))
                            ;; 硬契约 H1–H4：形状/dtype/可写（统一入口）
                            (res (if ,out
                                     (vt-check-out ,out out-shape final-dtype
                                                   :op-name "vt-fast-map")
                                     ;; 不填充分配：下面每条分支都会写满每个元素（含 0 维与 0 长度），
                                     ;; 先 memset 一趟纯属多一次全量写。
                                     (%alloc-vt out-shape final-dtype))))
                       ;; 别名保护统一走 vt-out-snapshot；重叠时退回 vt-map 全局快照路径。
                       ;; 但「输入就是 out 本身」的原地更新（`(vt-+ a b :out a)`）
                       ;; 逐元素读写同一位置，不依赖未读数据，可以留在快路径上：
                       ;; 判据收在 `%vt-unsafe-alias-p`（错位/翻转别名仍然快照）。
		       (if (and ,out
                                (%vt-unsafe-alias-p ,out (list ,@tvs)))
                           (vt-map (function ,op) ,@tvs :out ,out :dtype final-dtype)
			   ,(let* ((dtype-check
                                     `(and ,@(loop for tv in tvs
						   collect `(eq (vt-dtype ,tv) (vt-dtype res)))
                                           ;; 布尔结果**不进内联内核**（见 MASKABLE 处
                                           ;; 的说明）：内联循环按元素类型特化，写
                                           ;; (unsigned-byte 8) 时只做 `the` 截断。
                                           (not (eq (vt-dtype res) :bool))))
				   ;; 「可内联连续循环」的判定（类型声明驱动）。
				   ;; 注意 (or (= (vt-size ,tv) 1) ...)：标量/0 维/单元素输入
				   ;; 走的是 stride=0 的虚拟重复读，`%inline*-loop` 已按
				   ;; (if (= (vt-size a) 1) 0 1) 显式支持。
				   ;; 此前要求「输入形状必须等于输出形状」，于是
				   ;; (vt-+ 1M张量 2.5d0) 这种最常见的标量广播被判定为
				   ;; 不连续，掉进 strides/odometer 路径，实测慢 20x。
				   (simple-check
                                     `(and (vt-contiguous-p res)
					   ,@(loop for tv in tvs
						   collect `(or (= (vt-size ,tv) 1)
								 (and (vt-contiguous-p ,tv)
								      (equal (vt-shape ,tv) out-shape))))))
				   ;; 窄整型掩码快路径的适用 dtype。
				   ;;
				   ;; `:bool` 在这里，但必须走 **:bool 变体**的写回形式。
				   ;; 物理上 `:bool` 与 `:uint8` 同为 (unsigned-byte 8)，
				   ;; 而掩码内核的普通写回是 `%cast-to`（截断）：v 是 0.84
				   ;; 时写入 0、是 2 时写入 2。布尔结果的契约却是**真值化**
				   ;; （§17.1，`vt-map` 经 `vt-cast-fun` 走的正是 `%bool-flag`）：
				   ;; 于是同一个 `(vt-abs x :dtype :bool)` 会因走哪条路而给出
				   ;; (1 …) 或 (0 …)。
				   ;; 现在两条路合一：布尔结果进掩码内核，但写回改走 `%bool-flag`
				   ;; （宏的 :BOOL 参数），与 `vt-map` 逐位相同 —— 比较/判定类
				   ;; 算子的结果恒为 0/1 时两条写法等价，真值化只是把「非 0/1
				   ;; 的算子结果」也归到同一口径。
				   (maskable
                                     `(member (vt-dtype res)
					      '(:int8 :int16 :uint8 :uint16 :bool)))
				   (bool-mask
                                     `(eq (vt-dtype res) :bool)))
                              (cond
				((= n 1)
				 `(cond
				    (,dtype-check
				     (if ,simple-check
					 (%vt-inline1-fast ,op ,(first tvs) res)
					 (%vt-inline1-strided-fast ,op ,(first tvs) res)))
				    ((and ,simple-check ,maskable)
				     (if ,bool-mask
					 (%vt-mask1-fast ,op ,(first tvs) res :bool t)
					 (%vt-mask1-fast ,op ,(first tvs) res)))
				    (t (vt-map (function ,op) ,(first tvs)
					       :out res :dtype final-dtype))))
				((= n 2)
				 `(cond
				    (,dtype-check
				     ;; SIMD 抢在 simple-check 之前：它的 :row 形态
				     ;; （`(vt-+ A 行向量)` 这类 bias 相加）不满足
				     ;; simple-check 的「输入与结果同形」，却恰好是
				     ;; NN 里最常见、也最值得向量化的那一种。
				     (or (and *simd-ew2-fn*
					      (funcall *simd-ew2-fn* ',op
						       ,(first tvs) ,(second tvs) res))
					 (if ,simple-check
					     (%vt-inline2-fast ,op ,(first tvs) ,(second tvs) res)
					     (%vt-inline2-strided-fast ,op ,(first tvs)
							       ,(second tvs) res))))
				    (,maskable
				     (if ,bool-mask
					 (if ,simple-check
					     (%vt-mask2-fast ,op ,(first tvs) ,(second tvs) res
							     :bool t)
					     (%vt-mask2-strided-fast ,op ,(first tvs) ,(second tvs) res
								     :bool t))
					 (if ,simple-check
					     (%vt-mask2-fast ,op ,(first tvs) ,(second tvs) res)
					     (%vt-mask2-strided-fast ,op ,(first tvs) ,(second tvs) res))))
				    (t (vt-map (function ,op) ,(first tvs) ,(second tvs)
					       :out res :dtype final-dtype))))
				(t
				 `(if ,dtype-check
                                      (if ,simple-check
					  (%vt-inline3-fast ,op ,(first tvs) ,(second tvs) ,(third tvs) res)
					  (%vt-inline3-strided-fast ,op ,(first tvs) ,(second tvs) ,(third tvs) res))
                                      (vt-map (function ,op) ,(first tvs) ,(second tvs) ,(third tvs) :out res :dtype final-dtype))))))
                       res)))))))))

;;; ------------------------------------------------------------------
;;; 归约核心：vt-reduce
;;; ------------------------------------------------------------------

(defun get-reduction-identity (op element-type)
  "返回指定归约操作在给定元素类型下的初始值。"
  (declare (optimize (speed 3) (safety 0)))
  (case op
    (:sum (coerce 0 element-type))
    (:max (cond ((eq element-type 'double-float) +vt-dfloat-neg-inf+)
                ((eq element-type 'single-float) +vt-sfloat-neg-inf+)
                ((equal element-type '(signed-byte 64)) (- (expt 2 63)))
                ((equal element-type '(signed-byte 32)) (- (expt 2 31)))
                ((equal element-type '(unsigned-byte 64)) 0)
                ((equal element-type '(unsigned-byte 32)) 0)
                ((equal element-type '(unsigned-byte 16)) 0)
                ((equal element-type '(unsigned-byte 8)) 0)
                ((subtypep element-type 'integer) most-negative-fixnum)
                (t 0)))
    (:min (cond ((eq element-type 'double-float) +vt-dfloat-pos-inf+)
                ((eq element-type 'single-float) +vt-sfloat-pos-inf+)
                ((equal element-type '(signed-byte 64)) (1- (expt 2 63)))
                ((equal element-type '(signed-byte 32)) (1- (expt 2 31)))
                ((equal element-type '(unsigned-byte 64)) (1- (expt 2 64)))
                ((equal element-type '(unsigned-byte 32)) (1- (expt 2 32)))
                ((equal element-type '(unsigned-byte 16)) (1- (expt 2 16)))
                ((equal element-type '(unsigned-byte 8)) (1- (expt 2 8)))
                ((subtypep element-type 'integer) most-positive-fixnum)
                (t 0)))))

(defun vt-reduce (tensor axis init-val reducer-fn &key out dtype keepdims return-arg)
  "沿 AXIS 归约的核心原语（内部入口，语义基准）。

   参数个数与默认值（任务3 §6）：
     tensor      必需，张量/标量/序列，经 ensure-vt 归一
     axis        必需，nil=全局归约；整数或整数列表；负值按 numpy 规则折算
     init-val    必需，累加初值（必须与 reducer-fn 的语义匹配，如 sum→0，
                 max→-Inf/-most-negative，min→+Inf/+most-positive）
     reducer-fn  必需，二元归约函数；返回 (values acc update-arg-p)
     :out        可选。**硬契约**：形状必须精确等于归约结果形状（含
                 keepdims 后的形状）、dtype 必须精确等于结果 dtype、
                 必须可写。非连续 out 由本函数按真实 strides 写入。
     :dtype      可选。结果 dtype；与 :out 同时给出时必须一致（H5）。
     :keepdims   可选，保留被归约轴为长度 1。
     :return-arg 可选，同时返回 argmax/argmin 索引张量（dtype int32，本内部参数专用）。

   结果 dtype 由「输入 dtype + 显式 :dtype + init-val 类型」决定，
   **不由 out 决定**（§4.2 H3 严格相等契约）。"
  (declare (type (or null fixnum list) axis)
           (type function reducer-fn))
  (setf tensor (ensure-vt tensor))
  ;; H5：:dtype 与 :out 同时给出时必须一致；此处提前拦截，
  ;;     避免后续各分支重复实现（原实现仅在通用路径里检查一次）。
  (vt-check-out-dtype-consistency "vt-reduce" dtype out)
  (with-float-safe
    (let* ((in-shape (vt-shape tensor))
           (rank (length in-shape))
           (axes (vt-normalize-axes axis rank))
           (global (null axes))
           (out-shape (cond ((and global (not keepdims)) nil)
                            (global (make-list rank :initial-element 1))
                            ((not keepdims)
                             (loop for d in in-shape
                                   for i fixnum from 0
                                   unless (member i axes) collect d))
                            (t (loop for d in in-shape
                                     for i fixnum from 0
                                     collect (if (member i axes) 1 d)))))
           (axis-size (if axes
                          (reduce #'* (mapcar (lambda (a) (nth a in-shape)) axes)
                                  :initial-value 1)
                          (reduce #'* in-shape :initial-value 1))))
      (declare (fixnum rank axis-size))

      ;; 空输入：整个归约退化为「用 init-val 填充结果」。
      ;; 此处同样必须尊重 :out 契约（形状/dtype/可写），否则空输入会成为
      ;; 绕过硬契约的后门（原实现直接 make-vt、静默丢弃用户传入的 out）。
      (when (or (zerop axis-size) (zerop (vt-size tensor)))
        (let* ((empty-dtype (or dtype (vt-dtype tensor)))
               (empty-res (cond ((null out)
                                 (make-vt out-shape (or init-val 0) :dtype empty-dtype))
                                ;; out 已给出：校验后原地填充（支持非连续视图）
                                (t (vt-check-out out out-shape empty-dtype
                                                 :op-name "vt-reduce")
                                    (vt-fill out (or init-val 0))
                                    out))))
          (return-from vt-reduce
            (values empty-res
                    (when return-arg (make-vt out-shape 0 :dtype :int32))))))

      (let* ((final-dtype (cond
                            (dtype dtype)
                            ((and init-val (or (floatp init-val) (%inf-p init-val)))
                             :float64)
                            (t (vt-dtype tensor))))
	     ;; 硬契约：形状/dtype/可写统一由 vt-check-out 把关，
	     ;; 不再在此处散落 (error "vt-reduce: ...") 检查。
	     (res (if out
	              (vt-check-out out out-shape final-dtype :op-name "vt-reduce")
	              (make-vt out-shape 0 :dtype final-dtype))))

        ;; ================================================================
        ;; 快路径 1：连续 + 全局归约（axis=nil, 不 keepdims, 无 arg）
        ;; ================================================================
        (when (and global (not keepdims) (not return-arg)
                   (numberp init-val)
                   (vt-contiguous-p tensor)
                   ;; v0.4.1 修复（差分测试 R1）：自定义 reducer-fn 必须走
                   ;; 通用路径 —— 此前快路径 1 按 init-val 分派内建
                   ;; sum/max/min，任意 fn 的全局归约都被静默替换为求和。
                   ;; 仅当 fn 与内建语义严格对应时才允许快路径。
                   (or (and (eq reducer-fn #'+) (zerop init-val))
                       (and (eq reducer-fn #'max)
                            (= init-val +vt-dfloat-neg-inf+))
                       (and (eq reducer-fn #'min)
                            (= init-val +vt-dfloat-pos-inf+))))
          (let* ((size (vt-size tensor))
                 (in-data (vt-data tensor))
                 (in-off (vt-offset tensor))
                 (in-et (array-element-type in-data))
                 (res-data (vt-data res))
                 (res-off (vt-offset res)))
            (declare (type fixnum size in-off res-off))
            (labels ((store-fast (val)
                       (setf (aref (the (simple-array * (*)) res-data) res-off)
                             (vt-cast val final-dtype))
                       (return-from vt-reduce (values res nil))))
              (cond
                ((equal in-et 'double-float)
                 (let ((d (the (simple-array double-float (*)) in-data)))
                   (cond
                     ((and (typep init-val 'double-float) (zerop init-val))
                      (let ((acc 0.0d0)
			    (p in-off)
			    (end (the fixnum (+ in-off size))))
                        (declare (type double-float acc) (type fixnum p end))
                        (loop while (< p end) do (incf acc (aref d p)) (incf p))
                        (store-fast acc)))
                     ((= init-val +vt-dfloat-neg-inf+)
                      (let ((acc +vt-dfloat-neg-inf+)
			    (p in-off)
			    (end (the fixnum (+ in-off size))))
                        (declare (type double-float acc) (type fixnum p end))
                        (loop while (< p end) do                      
			  (let ((v (aref d p)))
                            (cond ((%nan-p v) (setf acc v) (return))
                                  ((> v acc) (setf acc v))))
                          (incf p))			
                        (store-fast acc)))
		     ((= init-val +vt-dfloat-pos-inf+)
		      (let ((acc +vt-dfloat-pos-inf+)
			    (p in-off)
			    (end (the fixnum (+ in-off size))))
			(declare (type double-float acc) (type fixnum p end))
			(loop while (< p end) do
			  (let ((v (aref d p)))
			    (cond ((%nan-p v) (setf acc v) (return))
				  ((< v acc) (setf acc v))))
			  (incf p))
			(store-fast acc))))))
                ((equal in-et 'single-float)
                 (let ((d (the (simple-array single-float (*)) in-data)))
                   (when (and (typep init-val 'single-float) (zerop init-val))
                     (let ((acc 0.0s0)
			   (p in-off)
			   (end (the fixnum (+ in-off size))))
                       (declare (type single-float acc) (type fixnum p end))
                       (loop while (< p end)
			     do (incf acc (aref d p))
				(incf p))
                       (store-fast acc)))))
                ((equal in-et '(signed-byte 32))
                 (when (eql init-val 0)
                   (let ((d (the (simple-array (signed-byte 32) (*)) in-data))
                         (acc 0)
			 (p in-off)
			 (end (the fixnum (+ in-off size))))
                     (declare (type (signed-byte 32) acc) (type fixnum p end))
                     (loop while (< p end)
			   do (incf acc (aref d p))
			      (incf p))
                     (store-fast acc))))
                ((equal in-et '(signed-byte 64))
                 (when (eql init-val 0)
                   (let ((d (the (simple-array (signed-byte 64) (*)) in-data))
                         (acc 0)
			 (p in-off)
			 (end (the fixnum (+ in-off size))))
                     (declare (type (signed-byte 64) acc) (type fixnum p end))
                     (loop while (< p end)
			   do (incf acc (aref d p))
			      (incf p))
                     (store-fast acc))))))))

        ;; ================================================================
        ;; 快路径 2：连续 + 末尾连续归约轴（无 arg）——消除 odometer
        ;; ================================================================
        (when (and (not global) (not return-arg)
                   (numberp init-val)
                   (vt-contiguous-p tensor)
                   (vt-contiguous-p res)
                   (loop for a in axes
                         for i from (- rank (length axes))
                         always (= a i)))
          (let* ((inner (the fixnum axis-size))
                 (outer (the fixnum (truncate (the fixnum (vt-size tensor)) inner)))
                 (in-data (vt-data tensor))
                 (in-off (vt-offset tensor))
                 (in-et (array-element-type in-data))
                 (res-data (vt-data res))
                 (res-off (vt-offset res))
                 (res-et (array-element-type res-data)))
            (macrolet ((cast-to (lt form)
                         (if (subtypep lt 'integer)
                             `(truncate ,form)
                             `(coerce ,form ',lt)))
                       (acc-init (lt form)
                         (if (subtypep lt 'integer)
                             `(the ,lt (truncate ,form))
                             `(the ,lt (coerce ,form ',lt))))
                       ;; out-lt: 输出元素类型；in-lt: 输入元素类型；
                       ;; acc-lt: 累加器类型（必须是 in-lt 与 out-lt 的提升类型）
                       ;; init-acc 在 outer 循环外只算一次（原版每次外层迭代都算一次）
                       (blk (out-lt in-lt acc-lt op)
                         `(progn
                            (let ((ip in-off) (opos res-off)
					      (init-acc (acc-init ,acc-lt init-val)))
                              (declare (type fixnum ip opos)
                                       (type ,acc-lt init-acc))
                              (dotimes (o outer)
                                (let ((acc init-acc))
                                  (declare (type ,acc-lt acc))
                                  (dotimes (i inner)
                                    (let ((v (aref (the (simple-array ,in-lt (*)) in-data) ip)))
                                      ,(ecase op
					 (:sum `(incf acc v))
					 (:max `(cond ((%nan-p v)
                                                       (setf acc (cast-to ,acc-lt v)))
                                                      ((> v acc)
                                                       (setf acc (cast-to ,acc-lt v)))))
					 (:min `(cond ((%nan-p v)
                                                       (setf acc (cast-to ,acc-lt v)))
                                                      ((< v acc)
                                                       (setf acc (cast-to ,acc-lt v)))))))
                                    (incf ip))
                                  (setf (aref (the (simple-array ,out-lt (*)) res-data) opos)
                                        (cast-to ,out-lt acc))
                                  (incf opos))))
                            (return-from vt-reduce (values res nil)))))
              (cond
                ;; ---- SUM ----
                ((eq reducer-fn #'+)
                 (cond
                   ((and (equal res-et 'double-float) (equal in-et 'double-float))
                    (blk double-float double-float double-float :sum))
                   ((and (equal res-et 'double-float) (equal in-et 'single-float))
                    (blk double-float single-float double-float :sum))
                   ((and (equal res-et 'double-float) (equal in-et '(signed-byte 64)))
                    (blk double-float (signed-byte 64) double-float :sum))
                   ((and (equal res-et 'double-float) (equal in-et '(signed-byte 32)))
                    (blk double-float (signed-byte 32) double-float :sum))
                   ((and (equal res-et 'single-float) (equal in-et 'single-float))
                    (blk single-float single-float single-float :sum))
                   ((and (equal res-et 'single-float) (equal in-et 'double-float))
                    (blk single-float double-float double-float :sum))
                   ((and (equal res-et '(signed-byte 64)) (equal in-et '(signed-byte 64)))
                    (blk (signed-byte 64) (signed-byte 64) (signed-byte 64) :sum))
                   ((and (equal res-et '(signed-byte 32)) (equal in-et '(signed-byte 32)))
                    (blk (signed-byte 32) (signed-byte 32) (signed-byte 32) :sum))))
                ;; ---- MAX ----
                ((eq reducer-fn #'max)
                 (cond
                   ((and (equal res-et 'double-float) (equal in-et 'double-float))
                    (blk double-float double-float double-float :max))
                   ((and (equal res-et 'double-float) (equal in-et 'single-float))
                    (blk double-float single-float double-float :max))
                   ((and (equal res-et 'single-float) (equal in-et 'single-float))
                    (blk single-float single-float single-float :max))
                   ((and (equal res-et 'single-float) (equal in-et 'double-float))
                    (blk single-float double-float double-float :max))
                   ((and (equal res-et '(signed-byte 64)) (equal in-et '(signed-byte 64)))
                    (blk (signed-byte 64) (signed-byte 64) (signed-byte 64) :max))
                   ((and (equal res-et '(signed-byte 32)) (equal in-et '(signed-byte 32)))
                    (blk (signed-byte 32) (signed-byte 32) (signed-byte 32) :max))))
                ;; ---- MIN ----
                ((eq reducer-fn #'min)
                 (cond
                   ((and (equal res-et 'double-float) (equal in-et 'double-float))
                    (blk double-float double-float double-float :min))
                   ((and (equal res-et 'double-float) (equal in-et 'single-float))
                    (blk double-float single-float double-float :min))
                   ((and (equal res-et 'single-float) (equal in-et 'single-float))
                    (blk single-float single-float single-float :min))
                   ((and (equal res-et 'single-float) (equal in-et 'double-float))
                    (blk single-float double-float double-float :min))
                   ((and (equal res-et '(signed-byte 64)) (equal in-et '(signed-byte 64)))
                    (blk (signed-byte 64) (signed-byte 64) (signed-byte 64) :min))
                   ((and (equal res-et '(signed-byte 32)) (equal in-et '(signed-byte 32)))
                    (blk (signed-byte 32) (signed-byte 32) (signed-byte 32) :min))))))))

        ;; ================================================================
        ;; 通用路径：任意轴 / keepdims / return-arg / 非连续
        ;; ================================================================
        (let* ((res-data (vt-data res))
               (res-offset (vt-offset res))
               (res-strides (vt-strides res))
               (res-idx (when return-arg (make-vt out-shape 0 :dtype :int32)))
               (res-idx-data (when res-idx (vt-data res-idx)))
               (res-idx-offset (when res-idx (vt-offset res-idx)))
               (res-idx-strides (when res-idx (vt-strides res-idx)))
               (in-data (vt-data tensor))
               (in-strides (vt-strides tensor))
               (in-offset (vt-offset tensor))
               (in-shape-vec (coerce in-shape 'simple-vector))
               (in-strides-vec (coerce in-strides 'simple-vector))
               (out-strides-map
                 (if global
                     (make-list rank :initial-element 0)
                     (loop for i from 0 below rank
                           if (member i axes) collect 0
                             else collect
				  (let ((out-idx (if keepdims i
                                                     (count-if-not (lambda (x) (member x axes))
								   (loop for j below i collect j)))))
				    (nth out-idx res-strides)))))
               (idx-strides-map
                 (if (or (not return-arg) global)
                     (make-list rank :initial-element 0)
                     (loop for i from 0 below rank
                           if (member i axes) collect 0
                             else collect
				  (let ((out-idx (if keepdims i
                                                     (count-if-not (lambda (x) (member x axes))
								   (loop for j below i collect j)))))
				    (nth out-idx res-idx-strides)))))
               (arg-strides
                 (if return-arg
                     (if global
                         (vt-compute-strides in-shape)
                         (let* ((red-shape (mapcar (lambda (a) (nth a in-shape)) axes))
                                (red-strides (vt-compute-strides red-shape))
                                (k -1))
                           (declare (fixnum k))
                           (loop for i fixnum below rank
                                 if (member i axes)
                                   collect (progn (incf k) (nth k red-strides))
                                 else collect 0)))
                     (make-list rank :initial-element 0)))
               (out-strides-vec (coerce out-strides-map 'simple-vector))
               (idx-strides-vec (coerce idx-strides-map 'simple-vector))
               (arg-strides-vec (coerce arg-strides 'simple-vector))
               (out-et (array-element-type res-data))
               (in-et (array-element-type in-data)))

          ;; 优化：res 为新建（make-vt 已零填充）且 init-val=0 时，跳过全量填充
          ;; res-idx 恒为新建零填充，无需再 fill
          (unless (and (null out) (numberp init-val) (zerop init-val))
            (vt-fill res init-val))

          (when (= rank 0)
            (let ((val (aref in-data in-offset)))
              (multiple-value-bind (new-acc do-update-arg)
                  (funcall reducer-fn init-val val)
                (setf (aref res-data res-offset) (vt-cast new-acc final-dtype))
                (if return-arg
                    (progn
                      (when do-update-arg
                        (setf (aref res-idx-data res-idx-offset) 0))
                      (return-from vt-reduce (values res res-idx)))
                    (return-from vt-reduce (values res nil))))))

          (macrolet
              ((cast-to (lt form)
                 (cond ((null lt) form)
                       ((subtypep lt 'integer) `(truncate ,form))
                       (t `(coerce ,form ',lt))))
               (define-loop (out-lt in-lt red-type with-arg)
                 (let ((out-array (if out-lt
                                      `(the (simple-array ,out-lt (*)) res-data)
                                      'res-data))
                       (in-array (if in-lt
                                     `(the (simple-array ,in-lt (*)) in-data)
                                     'in-data)))
                   `(let ((indices (make-array rank :element-type 'fixnum :initial-element 0)))
                      (declare (type (simple-array fixnum (*)) indices))
                      (let ((in-ptr in-offset)
                            (out-ptr res-offset)
                            ,@(when with-arg `((arg-ptr res-idx-offset) (arg-val 0))))
                        (declare (type fixnum in-ptr out-ptr
                                       ,@(when with-arg '(arg-ptr arg-val))))
                        (block outer-loop
                          (loop
                            (let* ((val (aref ,in-array in-ptr))
                                   (raw-acc (aref ,out-array out-ptr)))
                              ,(ecase red-type
                                 (:sum `(setf (aref ,out-array out-ptr)
                                              (cast-to ,out-lt (+ raw-acc val))))
				 (:max `(cond ((%nan-p val)
                                               (setf (aref ,out-array out-ptr)
                                                     (cast-to ,out-lt val))
                                               ,(when with-arg
                                                  `(setf (aref res-idx-data arg-ptr) arg-val)))
                                              ((%nan-p raw-acc) nil)
                                              ((> val raw-acc)
                                               (setf (aref ,out-array out-ptr)
                                                     (cast-to ,out-lt val))
                                               ,(when with-arg
                                                  `(setf (aref res-idx-data arg-ptr) arg-val)))))
                                 (:min `(cond ((%nan-p val)
                                               (setf (aref ,out-array out-ptr)
                                                     (cast-to ,out-lt val))
                                               ,(when with-arg
                                                  `(setf (aref res-idx-data arg-ptr) arg-val)))
                                              ((%nan-p raw-acc) nil)
                                              ((< val raw-acc)
                                               (setf (aref ,out-array out-ptr)
                                                     (cast-to ,out-lt val))
                                               ,(when with-arg
                                                  `(setf (aref res-idx-data arg-ptr) arg-val)))))
                                 (:custom
                                  (if with-arg
                                      `(multiple-value-bind (new-acc do-update-arg)
                                           (funcall reducer-fn raw-acc val)
                                         (setf (aref ,out-array out-ptr)
                                               (cast-to ,out-lt new-acc))
                                         (when do-update-arg
                                           (setf (aref res-idx-data arg-ptr) arg-val)))
                                      `(multiple-value-bind (new-acc)
                                           (funcall reducer-fn raw-acc val)
                                         (setf (aref ,out-array out-ptr)
                                               (cast-to ,out-lt new-acc)))))))
                            (let ((d (1- rank)))
                              (loop
                                (incf (aref indices d))
                                (incf in-ptr (svref in-strides-vec d))
                                (incf out-ptr (svref out-strides-vec d))
                                ,@(when with-arg
                                    `((incf arg-ptr (svref idx-strides-vec d))
                                      (incf arg-val (svref arg-strides-vec d))))
                                (when (< (aref indices d) (svref in-shape-vec d))
                                  (return))
                                (let ((dim (svref in-shape-vec d)))
                                  (decf in-ptr (* dim (svref in-strides-vec d)))
                                  (decf out-ptr (* dim (svref out-strides-vec d)))
                                  ,@(when with-arg
                                      `((decf arg-ptr (* dim (svref idx-strides-vec d)))
                                        (decf arg-val (* dim (svref arg-strides-vec d)))))
                                  (setf (aref indices d) 0)
                                  (decf d)
                                  (when (< d 0)
                                    (return-from outer-loop)))))))))))
               (generate-typed-cond (with-arg)
                 `(cond
                    ((eq reducer-fn #'+)
                     (cond
                       ((equal out-et 'double-float)
                        (cond ((equal in-et 'double-float) (define-loop double-float double-float :sum ,with-arg))
                              ((equal in-et 'single-float) (define-loop double-float single-float :sum ,with-arg))
                              ((equal in-et '(signed-byte 64)) (define-loop double-float (signed-byte 64) :sum ,with-arg))
                              ((equal in-et '(signed-byte 32)) (define-loop double-float (signed-byte 32) :sum ,with-arg))
                              (t (define-loop double-float nil :sum ,with-arg))))
                       ((equal out-et 'single-float)
                        (cond ((equal in-et 'single-float) (define-loop single-float single-float :sum ,with-arg))
                              ((equal in-et 'double-float) (define-loop single-float double-float :sum ,with-arg))
                              ((equal in-et '(signed-byte 64)) (define-loop single-float (signed-byte 64) :sum ,with-arg))
                              ((equal in-et '(signed-byte 32)) (define-loop single-float (signed-byte 32) :sum ,with-arg))
                              (t (define-loop single-float nil :sum ,with-arg))))
                       ((equal out-et '(signed-byte 64))
                        (cond ((equal in-et '(signed-byte 64)) (define-loop (signed-byte 64) (signed-byte 64) :sum ,with-arg))
                              ((equal in-et '(signed-byte 32)) (define-loop (signed-byte 64) (signed-byte 32) :sum ,with-arg))
                              ((equal in-et 'double-float)     (define-loop (signed-byte 64) double-float     :sum ,with-arg))
                              ((equal in-et 'single-float)     (define-loop (signed-byte 64) single-float     :sum ,with-arg))
                              (t (define-loop (signed-byte 64) nil :sum ,with-arg))))
                       ((equal out-et '(signed-byte 32))
                        (cond ((equal in-et '(signed-byte 32)) (define-loop (signed-byte 32) (signed-byte 32) :sum ,with-arg))
                              ((equal in-et '(signed-byte 64)) (define-loop (signed-byte 32) (signed-byte 64) :sum ,with-arg))
                              ((equal in-et 'double-float)     (define-loop (signed-byte 32) double-float     :sum ,with-arg))
                              ((equal in-et 'single-float)     (define-loop (signed-byte 32) single-float     :sum ,with-arg))
                              (t (define-loop (signed-byte 32) nil :sum ,with-arg))))
                       (t (define-loop nil nil :sum ,with-arg))))
                    ((eq reducer-fn #'max)
                     (cond
                       ((equal out-et 'double-float)
                        (cond ((equal in-et 'double-float) (define-loop double-float double-float :max ,with-arg))
                              ((equal in-et 'single-float) (define-loop double-float single-float :max ,with-arg))
                              ((equal in-et '(signed-byte 64)) (define-loop double-float (signed-byte 64) :max ,with-arg))
                              ((equal in-et '(signed-byte 32)) (define-loop double-float (signed-byte 32) :max ,with-arg))
                              (t (define-loop double-float nil :max ,with-arg))))
                       ((equal out-et 'single-float)
                        (cond ((equal in-et 'single-float) (define-loop single-float single-float :max ,with-arg))
                              ((equal in-et 'double-float) (define-loop single-float double-float :max ,with-arg))
                              ((equal in-et '(signed-byte 64)) (define-loop single-float (signed-byte 64) :max ,with-arg))
                              ((equal in-et '(signed-byte 32)) (define-loop single-float (signed-byte 32) :max ,with-arg))
                              (t (define-loop single-float nil :max ,with-arg))))
                       ((equal out-et '(signed-byte 64))
                        (cond ((equal in-et '(signed-byte 64)) (define-loop (signed-byte 64) (signed-byte 64) :max ,with-arg))
                              ((equal in-et '(signed-byte 32)) (define-loop (signed-byte 64) (signed-byte 32) :max ,with-arg))
                              ((equal in-et 'double-float)     (define-loop (signed-byte 64) double-float     :max ,with-arg))
                              ((equal in-et 'single-float)     (define-loop (signed-byte 64) single-float     :max ,with-arg))
                              (t (define-loop (signed-byte 64) nil :max ,with-arg))))
                       ((equal out-et '(signed-byte 32))
                        (cond ((equal in-et '(signed-byte 32)) (define-loop (signed-byte 32) (signed-byte 32) :max ,with-arg))
                              ((equal in-et '(signed-byte 64)) (define-loop (signed-byte 32) (signed-byte 64) :max ,with-arg))
                              ((equal in-et 'double-float)     (define-loop (signed-byte 32) double-float     :max ,with-arg))
                              ((equal in-et 'single-float)     (define-loop (signed-byte 32) single-float     :max ,with-arg))
                              (t (define-loop (signed-byte 32) nil :max ,with-arg))))
                       (t (define-loop nil nil :max ,with-arg))))
                    ((eq reducer-fn #'min)
                     (cond
                       ((equal out-et 'double-float)
                        (cond ((equal in-et 'double-float) (define-loop double-float double-float :min ,with-arg))
                              ((equal in-et 'single-float) (define-loop double-float single-float :min ,with-arg))
                              ((equal in-et '(signed-byte 64)) (define-loop double-float (signed-byte 64) :min ,with-arg))
                              ((equal in-et '(signed-byte 32)) (define-loop double-float (signed-byte 32) :min ,with-arg))
                              (t (define-loop double-float nil :min ,with-arg))))
                       ((equal out-et 'single-float)
                        (cond ((equal in-et 'single-float) (define-loop single-float single-float :min ,with-arg))
                              ((equal in-et 'double-float) (define-loop single-float double-float :min ,with-arg))
                              ((equal in-et '(signed-byte 64)) (define-loop single-float (signed-byte 64) :min ,with-arg))
                              ((equal in-et '(signed-byte 32)) (define-loop single-float (signed-byte 32) :min ,with-arg))
                              (t (define-loop single-float nil :min ,with-arg))))
                       ((equal out-et '(signed-byte 64))
                        (cond ((equal in-et '(signed-byte 64)) (define-loop (signed-byte 64) (signed-byte 64) :min ,with-arg))
                              ((equal in-et '(signed-byte 32)) (define-loop (signed-byte 64) (signed-byte 32) :min ,with-arg))
                              ((equal in-et 'double-float)     (define-loop (signed-byte 64) double-float     :min ,with-arg))
                              ((equal in-et 'single-float)     (define-loop (signed-byte 64) single-float     :min ,with-arg))
                              (t (define-loop (signed-byte 64) nil :min ,with-arg))))
                       ((equal out-et '(signed-byte 32))
                        (cond ((equal in-et '(signed-byte 32)) (define-loop (signed-byte 32) (signed-byte 32) :min ,with-arg))
                              ((equal in-et '(signed-byte 64)) (define-loop (signed-byte 32) (signed-byte 64) :min ,with-arg))
                              ((equal in-et 'double-float)     (define-loop (signed-byte 32) double-float     :min ,with-arg))
                              ((equal in-et 'single-float)     (define-loop (signed-byte 32) single-float     :min ,with-arg))
                              (t (define-loop (signed-byte 32) nil :min ,with-arg))))
                       (t (define-loop nil nil :min ,with-arg))))
                    (t
                     (cond
                       ((equal out-et 'double-float)
                        (cond ((equal in-et 'double-float) (define-loop double-float double-float :custom ,with-arg))
                              ((equal in-et 'single-float) (define-loop double-float single-float :custom ,with-arg))
                              ((equal in-et '(signed-byte 64)) (define-loop double-float (signed-byte 64) :custom ,with-arg))
                              ((equal in-et '(signed-byte 32)) (define-loop double-float (signed-byte 32) :custom ,with-arg))
                              (t (define-loop double-float nil :custom ,with-arg))))
                       ((equal out-et 'single-float)
                        (cond ((equal in-et 'single-float) (define-loop single-float single-float :custom ,with-arg))
                              ((equal in-et 'double-float) (define-loop single-float double-float :custom ,with-arg))
                              ((equal in-et '(signed-byte 64)) (define-loop single-float (signed-byte 64) :custom ,with-arg))
                              ((equal in-et '(signed-byte 32)) (define-loop single-float (signed-byte 32) :custom ,with-arg))
                              (t (define-loop single-float nil :custom ,with-arg))))
                       ((equal out-et '(signed-byte 64))
                        (cond ((equal in-et '(signed-byte 64)) (define-loop (signed-byte 64) (signed-byte 64) :custom ,with-arg))
                              ((equal in-et '(signed-byte 32)) (define-loop (signed-byte 64) (signed-byte 32) :custom ,with-arg))
                              ((equal in-et 'double-float)     (define-loop (signed-byte 64) double-float     :custom ,with-arg))
                              ((equal in-et 'single-float)     (define-loop (signed-byte 64) single-float     :custom ,with-arg))
                              (t (define-loop (signed-byte 64) nil :custom ,with-arg))))
                       ((equal out-et '(signed-byte 32))
                        (cond ((equal in-et '(signed-byte 32)) (define-loop (signed-byte 32) (signed-byte 32) :custom ,with-arg))
                              ((equal in-et '(signed-byte 64)) (define-loop (signed-byte 32) (signed-byte 64) :custom ,with-arg))
                              ((equal in-et 'double-float)     (define-loop (signed-byte 32) double-float     :custom ,with-arg))
                              ((equal in-et 'single-float)     (define-loop (signed-byte 32) single-float     :custom ,with-arg))
                              (t (define-loop (signed-byte 32) nil :custom ,with-arg))))
                       (t (define-loop nil nil :custom ,with-arg)))))))
            (if return-arg
                (generate-typed-cond t)
                (generate-typed-cond nil)))
          (values res res-idx))))))
