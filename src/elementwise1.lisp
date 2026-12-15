(in-package :clvt)

(defun %pow-odd-int-p (y)
  "y 是否为奇整数值（支持浮点表示的整数，如 -3.0d0）。"
  (cond ((integerp y) (oddp y))
        ((and (floatp y) (= y (ftruncate y))) (oddp (truncate y)))
        (t nil)))

(defun %pow-int-valued-p (y)
  "y 是否为整数值（整数或整值浮点）。"
  (or (integerp y)
      (and (floatp y) (= y (ftruncate y)))))

(defun %pow-op (x y nan)
  "逐元素幂的 C99 pow 特例表（对标 numpy.power 实数语义）。
   覆盖：pow(x,±0)=1、pow(±1,y)=1、pow(±0,y)=±0/±Inf（奇偶）、
   pow(±Inf,y)=±Inf/±0/NaN（整值奇偶）、pow(负底数,非整指数)=NaN。
   x/y 可为整数或浮点（vt-map 原始元素）；结果由写入层按 dtype 转换。"
  (labels ((pos-inf () sb-ext:double-float-positive-infinity)
           (neg-inf () sb-ext:double-float-negative-infinity))
    (cond
      ;; 1) pow(x, ±0) = 1（C99，含 NaN 底数与 ±Inf 底数）
      ((and (numberp y) (zerop y)) 1)
      ;; 2) NaN 底数
      ((and (floatp x) (%nan-p x)) x)
      ;; 3) pow(1, y) = 1（C99：含 y=NaN）
      ((and (numberp x) (= x 1)) 1)
      ;; 4) NaN 指数
      ((and (floatp y) (%nan-p y)) y)
      ;; 5) ±Inf 底数（y 非零非 NaN）
      ((and (floatp x) (%inf-p x))
       (cond ((not (%pow-int-valued-p y))
              (if (plusp x) (pos-inf) nan))       ; -Inf**非整数 → NaN
             ((minusp y)
              (if (and (minusp x) (%pow-odd-int-p y)) -0.0d0 0.0d0))
             (t
              (if (and (minusp x) (%pow-odd-int-p y)) (neg-inf) (pos-inf)))))
      ;; 6) ±Inf 指数（x 有限；x=±1 已被 3) 拦截）
      ((and (floatp y) (%inf-p y))
       (if (< (abs x) 1)
           (if (plusp y) 0.0d0 (pos-inf))
           (if (plusp y) (pos-inf) 0.0d0)))
      ;; 7) x = ±0（y 非零非 NaN）：正指数 → ±0，负指数 → ±Inf（奇偶定号）
      ((and (numberp x) (zerop x))
       (if (plusp y)
           (if (and (minusp x) (%pow-odd-int-p y)) -0.0d0 0.0d0)
           (if (and (minusp x) (%pow-odd-int-p y)) (neg-inf) (pos-inf))))
      ;; 8) 负底数 + 非整值指数 → NaN
      ((and (minusp x) (not (%pow-int-valued-p y))) nan)
      ;; 9) 常规幂（整数指数 → 精确；负整数指数的整数对由调用方处理）
      (t (expt x y)))))

;;; ---------------------------------------------------------------------------
;;; 具名幂内核（`vt-pow` 的两条 lambda 换成它们）
;;;
;;; 为什么必须具名：`vt-fast-map` 只在 `(function <symbol>)` 字面形式下做
;;; **编译期内联**，传 `lambda` 会退化成 `vt-map` 的 `funcall` 闭包路径 ——
;;; 每个元素多一次闭包调用，还在循环里反复建立 `handler-case` 的 handler 栈。
;;; 1M f64 实测：闭包版 `(vt-pow a 2.0d0)` 47.7 ms，裸 `expt` 循环 12.9 ms，
;;; 差额 35 ms 全部来自这层包装，与 pow 本身无关。
;;;
;;; 语义：与 `(expt x power)` **逐位相同**。这里刻意**不做**「整数指数 →
;;; 乘法链」的特化 —— 实测 `pow(x,2)` 与 `(x*x)` 有 0.05% 的输入位差、
;;; `pow(x,3)` 有 8.7%（libm 的 pow 并不对非精确平方退化到乘法）。
;;; 那是改数值不是提速。numpy 的 `np.power(arr, 2.0)` 之所以只要 0.45 ms，
;;; 正是因为它走 `fast_scalar_power` 的 `a*a` 分支，代价是与 C 库 pow
;;; 有 ulp 级差异；本库选择与 pow 一致。
;;;
;;; 每个内核都保留原 lambda 的 `realp` 判据：`(expt 负底数 非整数指数)`
;;; 在实数域无解，CL 允许返回复数，而本函数契约是「实数张量 + NaN」。
;;; 返回类型不收窄（`(or ...)` 而非 `the`），避免 SBCL 按派生类型在调用点
;;; 插返回值检查 —— 上一轮 `%softplus-df` 就是被这个坑掉的（NaN 不落在
;;; 收窄后的区间里，合法输入抛 TYPE-ERROR）。
(defmacro %def-pow-kernel (name lt ptype)
  "定义 (X P) → LT 的幂内核；PTYPE 为指数的声明类型（integer 或浮点）。

   实数分支用 `(the ,lt r)` 而不是 `(coerce r ',lt)`：`vt-fast-map` 的
   内联循环会用 `%CAST-TO` 包一层写回，而它对浮点目标的展开是
   `(coerce <form> 'single-float)`。若 `<form>` 的类型不可证，这就是
   每元素一次泛型 COERCE 调用 —— 1M 元素实测 35 ms，而裸 `expt` 循环
   只要 15 ms。`(expt double double)` 在实数分支只会是 double（浮点
   expt 不会给出有理数），断言成立且让上层那次 coerce 折叠成恒等。"
  `(defun ,name (x p)
     (declare (optimize (speed 3) (safety 0)))
     (let ((x (coerce x ',lt))
           (p (coerce p ',ptype)))
       (let ((r (expt x p)))
         (if (realp r)
             (coerce r ',lt)
             ,(if (eq lt 'double-float) '+vt-dfloat-nan+ '+vt-sfloat-nan+))))))

(%def-pow-kernel %pow-expt-f-df double-float double-float)
(%def-pow-kernel %pow-expt-f-sf single-float single-float)
(%def-pow-kernel %pow-expt-i-df double-float integer)
(%def-pow-kernel %pow-expt-i-sf single-float integer)

(defun %pow-op-df (x y)
  "`%pow-op` 的 double-float 具名实例（NaN 常量固化成字面量，便于内联）。"
  (%pow-op x y +vt-dfloat-nan+))

(defun %pow-op-sf (x y)
  "`%pow-op` 的 single-float 具名实例。"
  (%pow-op x y +vt-sfloat-nan+))

(defmacro %def-pow-run (name lt ptype nan)
  "生成「连续同形」标量幂循环：(IN OUT POWER) → 写入 OUT，返回 T。

   POWER 的声明类型必须固化成 PTYPE：`(expt x p)` 在 p 的类型未知时会走
   expt 的运行时分派，1M 元素实测多 8 ms；声明成 double-float 后 SBCL 直接
   展开到 libm pow 调用。调用方（`%POW-SCALAR-RUN`）负责先 `typep` 验过，
   所以这里的 `the` 断言成立。"
  `(defun ,name (in out power)
     (declare (optimize (speed 3) (safety 0)))
     (let ((d  (the (simple-array ,lt (*)) (vt-data in)))
           (od (the (simple-array ,lt (*)) (vt-data out)))
           (i0 (the fixnum (vt-offset in)))
           (o0 (the fixnum (vt-offset out)))
           (n  (the fixnum (vt-size in)))
           (pv (the ,ptype power)))
       (declare (type (simple-array ,lt (*)) d od)
                (type fixnum i0 o0 n))
       (loop for i fixnum from 0 below n do
         (setf (aref od (the fixnum (+ o0 i)))
               (let ((r (expt (aref d (the fixnum (+ i0 i))) pv)))
                 (if (typep r ',lt) r ,nan))))
       t)))

(%def-pow-run %pow-run-df-df  double-float double-float +vt-dfloat-nan+)
(%def-pow-run %pow-run-df-int double-float integer      +vt-dfloat-nan+)
(%def-pow-run %pow-run-sf-sf  single-float single-float +vt-sfloat-nan+)
(%def-pow-run %pow-run-sf-int single-float integer      +vt-sfloat-nan+)

(defun %pow-scalar-run (in out power)
  "连续、同形、同 dtype 的**标量指数**幂，逐元素写入 OUT。
   接管返回 T，不适配返回 NIL（§8.3 钩子约定）。

   为什么单开一条循环而不用 `vt-fast-map`：那条路会把算子编进**全部**
   dtype 分支（窄整型掩码、`:bool` 真值化……），于是内核既不能
   `declaim inline` —— 各分支里实参的元素类型互不相同，内联后
   `(coerce p 'integer)` 之类的形式会在别的分支上撞类型断言，编译期直接
   报一串 WARNING（零 WARNING 是门禁）；又必须穿过 `%CAST-TO` 的
   `(coerce <form> 'double-float)`。1M f64 实测：`vt-fast-map` 31.6 ms，
   裸 `expt` 循环 15.4 ms（libm pow 的硬下限，每次约 40 周期）。
   本循环把类型分派提到**循环外**，体内只剩 `aref` + `expt`。

   语义与 `(expt x power)` 逐位相同：**不做任何 coerce**，POWER 原样
   传给 expt —— 整数指数仍走 CL 的整数幂规则，不会被悄悄转成浮点指数
   （`(expt 2.5d0 2)` 与 `(expt 2.5d0 2.0d0)` 并不保证相同）。

   指数类型与元素类型不匹配的组合（f32 张量 × double 指数）一律返回 NIL：
   `(expt single double)` 按 double 算完再舍入，与 `(expt single single)`
   的中间精度不同，那属于数值变更而不是提速。"
  (unless (and (eq (vt-dtype in) (vt-dtype out))
               (equal (vt-shape in) (vt-shape out))
               (vt-contiguous-p in)
               (vt-contiguous-p out))
    (return-from %pow-scalar-run nil))
  (let ((dt (vt-dtype in)))
    (cond ((and (eq dt :float64) (typep power 'double-float))
           (%pow-run-df-df in out power))
          ((and (eq dt :float64) (integerp power))
           (%pow-run-df-int in out power))
          ((and (eq dt :float32) (typep power 'single-float))
           (%pow-run-sf-sf in out power))
          ((and (eq dt :float32) (integerp power))
           (%pow-run-sf-int in out power))
          (t nil))))

(defun vt-pow (vt power &key out dtype)
  "逐元素幂 VT**POWER。POWER 为标量指数或张量（张量时逐元素广播幂，
      对标 numpy.power，v0.4.x 起支持）。
      整数 + 非负整数指数 → 精确整数幂，保持整数 dtype；负整数指数按
      numpy 整型语义返回 0。其余走浮点幂并按 C99 pow 特例表处理
      非有限值（pow(-8,1/3)=NaN、pow(0,-1)=+Inf、pow(1,NaN)=1 等）。
      :out 契约同 vt-+。"
  (when (%cx-any-p vt power)
    (return-from vt-pow (%cx-op-pow vt power :out out :dtype dtype)))
  (let* ((raw-vt vt)                        ; ensure 之前的原始实参，见下
         (vt (ensure-vt vt)))
    ;; POWER 可以是 Lisp 数（标量指数）或张量/嵌套序列（逐元素广播幂）。
    ;; 原判据 `(vt-p power)` 对 list/vector 为假，于是 `(vt-pow a '(2 2))`
    ;; 进入标量分支、把整个列表当指数对象参与 `(expt x list)`（异常被吞成
    ;; NaN）。np.power 的第二个操作数本来就是 array_like，判「是否标量」。
    (if (not (numberp power))
        ;; ---- 张量指数：逐元素广播幂（自然提升，与 numpy.power 一致）----
        ;; 张量指数这条路原本用 `(vt-promote-type (vt-dtype vt) (vt-dtype power))`，
        ;; 而 vt 已被 ensure-vt —— 于是 `(vt-pow 2.0d0 f32数组)` 的底数是
        ;; float64 的 0 维张量，弱标量身份丢失，结果升宽成 float64；反过来
        ;; `(vt-pow f32数组 2)` 走标量指数分支得 float32。交换顺序换 dtype
        ;; 违反 §16.31 NEP 50。用 `%weak-final-dtype` 按**原始实参**判定。
        ;;
        ;; 结果 dtype 必须显式下传：`vt-map` 只看到两个已 ensure 的张量，
        ;; 让它自己推断等于白算一遍（也是升宽的现场）。全张量输入下
        ;; `%op-final-dtype` 与 `vt-promote-type` 等价，故不改变既有行为。
        (let* ((raw-p power)
               (p (ensure-vt raw-p))
               (promoted (or dtype (%weak-final-dtype raw-vt vt raw-p p)))
               (int-result (member promoted
                                   '(:int8 :int16 :int32 :int64 :uint8 :uint16))))
          (if int-result
              ;; numpy 整型幂：负整数指数 → 0（C99 pow 后截断为整型）
              (vt-map (lambda (x y) (if (minusp y) 0 (expt x y)))
                      vt p :out out :dtype promoted)
              ;; 实数幂：具名内核 + vt-fast-map 走编译期内联（见 %DEF-POW-KERNEL）。
              ;; 这一支原本是 lambda，1M f64 实测 47.7 ms，其中 35 ms 是闭包
              ;; 与 handler-case 的逐元素开销。
              (if (eq promoted :float32)
                  (vt-fast-map (function %pow-op-sf) vt p
                               :out out :dtype promoted)
                  (vt-fast-map (function %pow-op-df) vt p
                               :out out :dtype promoted))))
        ;; ---- 标量指数：原路径 ----
        (let* ((in-dt (vt-dtype vt))
               (int-pow-p (and (integerp power) (plusp power)))
               ;; 整数基 + 正整数指数 → 保持整数 dtype（对标 numpy）；
               ;; `:bool` 基先升到 :int64（CONVENTIONS §17.10.1 的
               ;; 「布尔 ⊔ 弱整数标量 → :int64」同一条规则）；
               ;; 其余一律浮点（float32 进 float32 出，整数→float64）。
               (dt (cond (dtype dtype)
                         ((and int-pow-p (member in-dt '(:int8 :int16 :int32 :int64
                                                         :uint8 :uint16)))
                          in-dt)
                         ((and int-pow-p (eq in-dt :bool)) :int64)
                         ((eq in-dt :float32) :float32)
                         (t :float64)))
               (nan (vt-get-nan (if (member dt '(:float64 :float32)) dt :float64))))
          (cond
            (int-pow-p
             (vt-map (lambda (x) (expt x power)) vt :out out :dtype dt))
            (t
             (let* ((vf (if (member dt '(:float64 :float32)) vt (vt-astype vt dt)))
                    (res (or out (%alloc-vt (vt-shape vf) dt))))
               ;; 连续同形 + 连续 out：专用循环（理由见 %POW-SCALAR-RUN）。
               ;; 这一条覆盖绝大多数调用（`:out` 或临时结果 + 连续输入），
               ;; 其余形态（行/列广播、非连续 out）落到下面的内联/闭包路径。
               (when (%pow-scalar-run vf res power)
                 (return-from vt-pow res))
               ;; 快路径的前提：输入已是结果 dtype，且指数的浮点类型与它一致。
               ;; 不一致时（如 f32 张量 × double 指数）保留原 lambda ——
               ;; vt-fast-map 会把单元素实参转成结果 dtype，而 `(expt single
               ;; single)` 与 `(expt single double)` 的中间精度不同（后者按
               ;; double 算完再舍入），那属于数值变更，不在「只提速」范围内。
               (if (and (eq (vt-dtype vf) dt)
                        (if (eq dt :float64)
                            (or (integerp power) (typep power 'double-float))
                            (or (integerp power) (typep power 'single-float))))
                   (cond ((integerp power)
                          ;; 非正整数指数（0 / 负数）；正整数在 INT-POW-P 分支。
                          (if (eq dt :float32)
                              (vt-fast-map (function %pow-expt-i-sf) vf power
                                           :out out :dtype dt)
                              (vt-fast-map (function %pow-expt-i-df) vf power
                                           :out out :dtype dt)))
                         ((eq dt :float32)
                          (vt-fast-map (function %pow-expt-f-sf) vf power
                                       :out out :dtype dt))
                         (t
                          (vt-fast-map (function %pow-expt-f-df) vf power
                                       :out out :dtype dt)))
                   (vt-map (lambda (x)
                             (let ((result (handler-case (expt x power)
                                             (error () nan))))
                               (if (realp result) result nan)))
                           vf :out out :dtype dt)))))))))

(defun vt-expt (vt power &key out dtype)
  "vt-pow 的别名（CL 习惯命名）。语义与参数契约见 vt-pow。"
  (vt-pow vt power :out out :dtype dtype))

(defun vt-square (vt &key out dtype)
  "逐元素平方。特化为 vt-fast-map #'* 以避免 vt-pow 的 handler-case/expt/realp 开销。"
  (when (%cx-any-p vt)
    (return-from vt-square
      (let* ((in (ensure-vt vt))
             (dt (%cx-result-complex-dtype (vt-dtype in) dtype "VT-SQUARE")))
        (vt-fast-map (function %cop-square) in :out out :dtype dt))))
  (vt-fast-map #'* vt vt :out out :dtype dtype))
  "逐元素平方。特化为 vt-fast-map #'* 以避免 vt-pow 的
      handler-case/expt/realp 开销。:out 契约同 vt-+。"

(defun vt-sqrt (vt &key out dtype)
  "逐元素平方根。负数输入返回 NaN（对标 numpy，不抛条件）。
      整数输入输出 float64，float32 进 float32 出。:out 契约同 vt-+。"
  (when (%cx-any-p vt)
    (return-from vt-sqrt
      (let* ((in (ensure-vt vt))
             (dt (%cx-result-complex-dtype (vt-dtype in) dtype "VT-SQRT")))
        (vt-fast-map (function %cop-sqrt) in :out out :dtype dt))))
(let ((dt (%infer-float-dtype vt dtype)))
    (%float-map-pair %op-sqrt-df %op-sqrt-sf vt out dt)))

(defun vt-log (vt &key base out dtype)
  "逐元素自然对数；:base 给定时为换底对数。
      语义对标 numpy.log：x>0 正常；x=0 → -Inf（或 log(base)<0 时 +Inf）；
      x<0 → NaN；非法 base（<=0 或 =1）→ 全 NaN。
      整数输入输出 float64，float32 进 float32 出。:out 契约同 vt-+。

  性能：base 缺省 / base=2.0d0 / base=10.0d0 三种最常见情形走
  `%float-map-pair` 的编译期内联循环（原实现对每种情形都用 lambda，
  一律回退 vt-map 的 funcall 路径，1M 元素实测 log 57ms / log2 103ms）；
  任意其它 base 仍是 lambda 路径（base 是运行期变量，无法内联）。"
  ;; 判据用 %CX-ANY-P 而非 %CX-TENSOR-P：后者对 list 返回 NIL，
  ;; (vt-log (list #C(0 1))) 会掉进实数路径（log(-1+0i) 从 πi 变成 NaN）。
  (when (%cx-any-p vt)
    (return-from vt-log
      (let* ((in (ensure-vt vt))
             (dt (%cx-result-complex-dtype (vt-dtype in) dtype "VT-LOG")))
        (if base
            (vt-map (lambda (z) (%cop-log-base z base)) in :out out :dtype dt)
            ;; 无 base 是常见情形：走 vt-fast-map 的内联循环（原先误用 vt-map，
            ;; 每元素一次 funcall + 泛型 aref —— %cop-log 在白名单里也白搭）。
            (vt-fast-map (function %cop-log) in :out out :dtype dt)))))
  (let ((dt (%infer-float-dtype vt dtype)))
    (cond
      ((null base)
       (%float-map-pair %op-log-df %op-log-sf vt out dt))
      ((eql base 2.0d0)
       (%float-map-pair %op-log2-df %op-log2-sf vt out dt))
      ((eql base 10.0d0)
       (%float-map-pair %op-log10-df %op-log10-sf vt out dt))
      ((or (<= base 0) (= base 1))
       (let ((nan (vt-get-nan dt)))
         (vt-map (lambda (x) (declare (ignore x)) nan)
                 (%coerce-float-input (ensure-vt vt) dt) :out out :dtype dt)))
      (t
       (let* ((nan (vt-get-nan dt))
              (neginf (vt-get-neg-inf dt))
              (posinf (vt-get-pos-inf dt))
              (zero-result (if (plusp (log base)) neginf posinf)))
         (vt-map (lambda (x)
                   (if (> x 0)
                       (log x base)
                       (if (zerop x) zero-result nan)))
                 (%coerce-float-input (ensure-vt vt) dt) :out out :dtype dt))))))

(defun vt-log10 (vt &key out dtype)
  "逐元素常用对数（底 10）。语义等价 (vt-log vt :base 10)。
      :out 契约同 vt-+。"
  (when (%cx-any-p vt)
    (return-from vt-log10
      (let* ((in (ensure-vt vt))
             (dt (%cx-result-complex-dtype (vt-dtype in) dtype "VT-LOG10")))
        (vt-fast-map (function %cop-log10) in :out out :dtype dt))))
  (%float-map-pair %op-log10-df %op-log10-sf vt out
                   (%infer-float-dtype vt dtype)))

(defun vt-log2 (vt &key out dtype)
  "逐元素二进制对数（底 2）。语义等价 (vt-log vt :base 2)。
      :out 契约同 vt-+。"
  (when (%cx-any-p vt)
    (return-from vt-log2
      (let* ((in (ensure-vt vt))
             (dt (%cx-result-complex-dtype (vt-dtype in) dtype "VT-LOG2")))
        (vt-fast-map (function %cop-log2) in :out out :dtype dt))))
  (%float-map-pair %op-log2-df %op-log2-sf vt out
                   (%infer-float-dtype vt dtype)))

(defun vt-abs (vt &key out dtype)
  "逐元素绝对值。整数保持整数 dtype（对标 numpy.abs）。
      :out 契约同 vt-+。"
  (when (%cx-any-p vt)
    (return-from vt-abs (%cx-op-abs vt :out out :dtype dtype)))
  (vt-fast-map #'abs vt :out out :dtype dtype))

(declaim (inline %sign1))
(defun %sign1 (x)
  "符号函数：-1/0/+1，NaN 传播，浮点零一律返回 +0.0（对标 numpy.sign）。
   浮点分支用 (float 1 x) 而非字面 1.0d0 —— 后者写进 single-float 数组
   会触发 specialized-array 类型错误。"
  (cond ((%nan-p x) x)
        ((zerop x)    (if (floatp x) (float 0.0 x) 0))
        ((plusp x)    (if (floatp x) (float 1 x) 1))
        (t            (if (floatp x) (float -1 x) -1))))

(defun vt-signum (vt &key out dtype)
  "逐元素符号函数（-1 / 0 / +1）。整数保持整数 dtype，
      NaN 原样传播。:out 契约同 vt-+。
      v0.4.x 修复：signum(-0.0) 原 CL 语义返回 -0.0，现对浮点零
      统一返回 +0.0（对标 numpy.sign：sign(-0.0)=0.0）。
      v0.4.3：改用内联字面算子 %sign1（原匿名 lambda 让 vt-map 退回
      funcall + 泛型 aref，1M 元素 69ms）。"
  (when (%cx-any-p vt)
    (return-from vt-signum
      (let* ((in (ensure-vt vt))
             (dt (%cx-result-complex-dtype (vt-dtype in) dtype "VT-SIGNUM")))
        (vt-fast-map (function %cop-signum) in :out out :dtype dt))))
  (vt-fast-map #'%sign1 vt :out out :dtype dtype))

;;; ------------------------------------------------------------------
;;; 谓词族的具名算子（v0.4.21）
;;;
;;; 为什么必须具名：`vt-fast-map` 只有在**第一实参是 `(function <符号>)`** 时
;;; 才能把算子内联进 `%mask1-loop`；写成 `(lambda …)` 就直接 `apply #'vt-map`
;;; 走闭包路径 —— 每元素一次 funcall + 两次泛型 AREF。1M float64 实测：
;;;   · 闭包路径  vt-positive-p 29ms / vt-zero-p 32ms / vt-even-p 65ms
;;;   · 具名内联  vt-isnan   1.7ms（同一形状、同一写回机制）
;;; 差 17~38 倍。算子体与原来的 lambda **逐字相同**，只是给了名字并
;;; `declaim inline`；返回值取 0/1（整数），写回仍由内核的 `%bool-flag`
;;; （:bool）/`%cast-to`（其它 dtype）决定，故与旧路径逐位一致。
;;;
;;; 注意：算子体必须**只用单元素原语**，不能再用 `with-float-safe` ——
;;; `vt-fast-map` 外层已经屏蔽过一次（§7.1）。
;;; ------------------------------------------------------------------

(declaim (inline %pred-positive %pred-negative %pred-zero %pred-nonzero
                 %pred-even %pred-odd))

(defun %pred-positive (v) (if (> v 0.0d0) 1 0))
(defun %pred-negative (v) (if (< v 0.0d0) 1 0))
(defun %pred-zero (v) (if (zerop v) 1 0))
(defun %pred-nonzero (v) (if (zerop v) 0 1))

(defun %pred-even (v)
  "偶数判定：NaN/±Inf → 0；非整数 → 0；其余按 FLOOR 后的整数值判偶。"
  (cond ((or (%nan-p v) (%inf-p v)) 0)
        ((and (floatp v) (/= v (floor v))) 0)
        (t (if (evenp (floor v)) 1 0))))

(defun %pred-odd (v)
  "奇数判定：NaN/±Inf → 0；非整数 → 0；其余按 FLOOR 后的整数值判奇。"
  (cond ((or (%nan-p v) (%inf-p v)) 0)
        ((and (floatp v) (/= v (floor v))) 0)
        (t (if (oddp (floor v)) 1 0))))

(defun vt-positive-p (vt &key out (dtype :bool))
  "逐元素正数判定，返回 **:bool** 布尔张量（CONVENTIONS §17）。
      对标 numpy 的符号过滤语义（>0）。NaN 比较恒假 → False。:out 契约同 vt-=。"
  (vt-fast-map #'%pred-positive vt :out out :dtype dtype))

(defun vt-negative-p (vt &key out (dtype :bool))
  "逐元素负数判定，返回 **:bool** 布尔张量。NaN 比较恒假 → False。:out 契约同 vt-=。"
  (vt-fast-map #'%pred-negative vt :out out :dtype dtype))

(defun vt-zero-p (vt &key out (dtype :bool))
  "逐元素零判定，返回 **:bool** 布尔张量。:out 契约同 vt-=。"
  (vt-fast-map #'%pred-zero vt :out out :dtype dtype))

(defun vt-nonzero-p (vt &key out (dtype :bool))
  "逐元素非零判定，返回 **:bool** 布尔张量。:out 契约同 vt-=。
      这是库内「真值化」的公共算子：任何需要布尔掩码的地方（复数 any/all、
      索引选择）都经由它，因此它的结果 dtype 是 :bool 而非 :int8 很关键。
      性能：具名算子 + `vt-fast-map` 内联（见本节顶部注释），1M float64
      31ms → 2.0ms；:bool 输入另有 ub8 一格，11ms → 1.7ms。
      **vt-count-nonzero / vt-where 单参形式 / vt-argwhere 的掩码都从这里来**，
      所以这一格的收益会被它们整体继承。"
  (vt-fast-map #'%pred-nonzero vt :out out :dtype dtype))

(defun vt-even-p (vt &key out (dtype :bool))
  "逐元素偶数判定，返回 **:bool** 布尔张量。
      NaN/±Inf 视为非偶数 → False；非整数值视为非偶数 → False
      （对标模拟基准 v%2==0）。:out 契约同 vt-=。"
  (when (%cx-reject vt)
    (error "vt-even-p: 不支持复数输入（numpy 同样拒绝）。见 CONVENTIONS §16.11"))
  (vt-fast-map #'%pred-even vt :out out :dtype dtype))

(defun vt-odd-p (vt &key out (dtype :bool))
  "逐元素奇数判定，返回 **:bool** 布尔张量。
      NaN/±Inf 视为非奇数 → False；非整数值视为非奇数 → False
      （对标模拟基准 v%2==1）。:out 契约同 vt-=。"
  (when (%cx-reject vt)
    (error "vt-odd-p: 不支持复数输入（numpy 同样拒绝）。见 CONVENTIONS §16.11"))
  (vt-fast-map #'%pred-odd vt :out out :dtype dtype))

(defun %mod-nan-or-inf-p (x)
  "取模语境下的非有限值判定（需已屏蔽浮点陷阱）。"
  (and (floatp x) (%nan-or-inf-p x)))

(declaim (inline %mod-float-nan))
(defun %mod-float-nan (x)
  "取模遇 NaN 时的返回值。写入按输出 dtype 转换，恒返 double NaN 即可。"
  (declare (ignore x))
  +vt-dfloat-nan+)

(defun %float-exact-rational (x)
  "浮点的精确有理数值（integer-decode-float）。
   注意不能用 rationalize：它取区间内最简分数而非精确值。"
  (multiple-value-bind (sig exp sign) (integer-decode-float x)
    (* sig (expt 2 exp) sign)))

(defun %float-fmod-exact (x y)
  "精确 fmod（IEEE 754：fmod 结果必然可被输入格式精确表示，coerce 无舍入）。
   返回与 x 同号。仅用于 float32 语境（任一操作数为 single-float）；
   float64 语境的 (mod double double) 误差 ≤ 1ulp，走容差路径。"
  (let ((rx (%float-exact-rational x)) (ry (%float-exact-rational y)))
    (multiple-value-bind (q r) (truncate rx ry)
      (declare (ignore q))
      (coerce r (if (or (typep x 'double-float) (typep y 'double-float))
                    'double-float 'single-float)))))

(defun %exact-float-mod (x y)
  "浮点 mod（结果与除数同号，对标 numpy.remainder）。
   v0.4.x 修复：实测 SBCL 的 (mod single single) 存在数十 ulp 舍入误差，
   且 numpy 的 float32 remainder 并非精确 fmod——其算法为：
     r = fmod(a, b)（精确）
     若 r ≠ 0 且 sign(r) ≠ sign(b)：r = r + b（float32 算术，含一次舍入）
     修正后若符号仍与 b 不符（加法进位所致）→ 0
   本函数逐算法复刻该语义；float64 语境沿用 (mod double double)
   （误差 ≤ 1ulp，通过容差比对）。混合整型操作数沿用 CL 语义。"
  (if (and (floatp x) (floatp y)
           (or (typep x 'single-float) (typep y 'single-float)))
      (let ((r (%float-fmod-exact x y)))
        (cond ((= r 0.0f0) r)
              ((or (and (plusp r) (minusp y))
                   (and (minusp r) (plusp y)))
               (let ((r2 (+ r y)))
                 (if (or (and (plusp r2) (minusp y))
                         (and (minusp r2) (plusp y)))
                     0.0f0
                     r2)))
              (t r)))
      (mod x y)))

(defun %exact-float-rem (x y)
  "浮点 rem（结果与被除数同号，对标 numpy.fmod = C fmodf，精确）。"
  (if (and (floatp x) (floatp y)
           (or (typep x 'single-float) (typep y 'single-float)))
      (%float-fmod-exact x y)
      (rem x y)))

(defun vt-mod (vt divisor &key out dtype)
  "逐元素取模。DIVISOR 可为标量或张量（自动广播）。
   语义对标 numpy.remainder：结果与除数同号；
   除数为 0 时按 numpy dtype 语义（v0.3.6 起）：
   浮点语境（任一操作数为浮点）→ NaN；整型语境 → 0；
   NaN 任一侧出现 → NaN；被除数为 ±Inf → NaN；除数为 ±Inf → 被除数本身。

   布尔输入（CONVENTIONS §17.3）：结果 dtype 取 **:int8** —— 余数不是
   布尔量（numpy：`np.mod(bool, bool)` → int8）。"
  (when (%cx-reject vt divisor)
    (error "vt-mod: 不支持复数输入（numpy 同样拒绝）。见 CONVENTIONS §16.11"))
  (when (and (null dtype) (%all-bool-tensors-p (list vt divisor)))
    (setf dtype :int8))
(flet ((zero-div (x)
           ;; numpy 语义：浮点语境零除 → NaN，整型语境 → 0
           (if (floatp x) (%mod-float-nan x) 0)))
    (if (numberp divisor)
  (vt-map (lambda (x)
                (cond ((%mod-nan-or-inf-p x) (%mod-float-nan x))
                      ((%mod-nan-or-inf-p divisor) (%mod-float-nan x))
                      ((and (numberp divisor) (zerop divisor)) (zero-div x))
                      ((and (floatp divisor) (%inf-p divisor)) x)
                      (t (%exact-float-mod x divisor))))
              vt :out out :dtype dtype)
      (vt-map (lambda (x y)
                (cond ((%mod-nan-or-inf-p x) (%mod-float-nan x))
                      ((%mod-nan-or-inf-p y) (%mod-float-nan x))
                      ((zerop y) (zero-div x))
                      ((and (floatp y) (%inf-p y)) x)
                      (t (%exact-float-mod x y))))
              vt divisor :out out :dtype dtype))))

(defun vt-rem (vt divisor &key out dtype)
  "逐元素余数。DIVISOR 可为标量或张量（自动广播）。
   CL:rem 为截断除法余数（与被除数同号），对标 numpy.fmod
   （docstring 曾误标 numpy.remainder，现已更正）。
   除数为 0 时按 numpy dtype 语义（v0.3.6 起）：
   浮点语境（任一操作数为浮点）→ NaN；整型语境 → 0；
   NaN 任一侧 → NaN；被除数为 ±Inf → NaN；除数为 ±Inf → 被除数本身。

   布尔输入（CONVENTIONS §17.3）：结果 dtype 取 **:int8** —— 与 `vt-mod`
   同一条规则（numpy：`np.fmod(bool, bool)` → int8）。原实现漏了这一步，
   于是 `(vt-rem b b)` 返回 `:bool`，而 `(vt-mod b b)` 返回 `:int8`：
   同一族余数函数的 dtype 不一致，且 :bool 结果会把非零余数压成 1。"
    (when (%cx-reject vt divisor)
    (error "vt-rem: 不支持复数输入（numpy 同样拒绝）。见 CONVENTIONS §16.11"))
  (when (and (null dtype) (%all-bool-tensors-p (list vt divisor)))
    (setf dtype :int8))
(flet ((zero-div (x)
           ;; numpy 语义：浮点语境零除 → NaN，整型语境 → 0
           (if (floatp x) (%mod-float-nan x) 0)))
    (if (numberp divisor)
  (vt-map (lambda (x)
                (cond ((%mod-nan-or-inf-p x) (%mod-float-nan x))
                      ((%mod-nan-or-inf-p divisor) (%mod-float-nan x))
                      ((zerop divisor) (zero-div x))
                      ((and (floatp divisor) (%inf-p divisor)) x)
                      (t (%exact-float-rem x divisor))))
              vt :out out :dtype dtype)
      (vt-map (lambda (x y)
                (cond ((%mod-nan-or-inf-p x) (%mod-float-nan x))
                      ((%mod-nan-or-inf-p y) (%mod-float-nan x))
                      ((zerop y) (zero-div x))
                      ((and (floatp y) (%inf-p y)) x)
                      (t (%exact-float-rem x y))))
              vt divisor :out out :dtype dtype))))

(defun vt-atan2 (vty vtx &key out dtype)
  "逐元素双参数反正切 atan2(y, x)。参数顺序 VTY, VTX。
      整数输入输出 float64，float32 进 float32 出。:out 契约同 vt-+。

      dtype 提升（v0.4.20 修复）：原实现直接把 `:#'atan` 交给 `vt-fast-map`，
      结果 dtype 走 `%op-final-dtype` 的**纯提升**规则 —— `bool ⊔ bool` 得
      `:bool`、`int64 ⊔ int64` 得 `:int64`。于是
        (vt-atan2 int64数组 int64数组) → :int64，值 **全 0**
        (vt-atan2 bool数组  bool数组 ) → :bool，  值 **全 0**
      因为 0.785… 写进整数/布尔数组被截断成 0。本函数的 docstring 一直写
      「整数输入输出 float64」，实现却从未做到。现在按 `%infer-float-dtype`
      的同一条规则显式推导：float32 进 float32 出，其余一律 float64。
      （numpy 对整数/布尔输入给 float16，本库无 float16，统一 float64，
      见 CONVENTIONS §17.10.11。）"
    (when (%cx-reject vty vtx)
    (error "vt-atan2: 不支持复数输入（numpy 同样拒绝）。见 CONVENTIONS §16.11"))
(let* ((a (ensure-vt vty))
       (b (ensure-vt vtx))
       ;; 弱标量（NEP 50，§16.31）：`(vt-atan2 f32数组 1.5d0)` 应保持
       ;; float32。原写法 promote 的是两个已 ensure 的值，标量已成
       ;; float64 0 维张量，于是恒得 float64 —— 与本函数 docstring
       ;; 「float32 进 float32 出」直接矛盾。`%weak-float-dtype` 已经
       ;; 就是「float32 或 float64」，不必再套一层判断。
       (dt (or dtype (%weak-float-dtype vty a vtx b))))
  (vt-fast-map (function atan)
               (%coerce-float-input a dt)
               (%coerce-float-input b dt)
               :out out :dtype dt)))

;; floor 族对 NaN/±Inf 统一传播本身（对标 numpy：floor/ceil/trunc/round(nan)=nan，
;; floor(±inf)=±inf）。SBCL 对非有限值直接调用 floor/round 会 signal
;; FLOATING-POINT-INVALID-OPERATION（trap 屏蔽也无法避免），必须显式拦截。
(defmacro %floor-family-body (x op)
  ;; 对标 numpy：结果为 ±0 时符号跟随输入（floor/trunc(-0.5)=-0.0，
  ;; ceil(-0.5)=-0.0）；CL floor 族对 (-0.5,0) 区间返回泛化整数 0（恒 +0），
  ;; 需显式恢复负零符号。
  `(if (and (floatp ,x) (%nan-or-inf-p ,x))
       ,x
       (let ((res (nth-value 0 (,op ,x divisor))))
         (if (floatp ,x)
             (if (and (zerop res) (minusp (float-sign ,x)))
                 (- (float 0.0 ,x))
                 (float res ,x))
             res))))

;;; ------------------------------------------------------------------
;;; 取整族的 DIVISOR=1 特化（v0.4.3 性能修复）
;;;
;;; 原实现四个函数统一写成
;;;     (vt-map (lambda (x) (%floor-family-body x op)) vt ...)
;;; 闭包会让 vt-fast-map 的算子内联**彻底失效** —— 该宏只认 #'symbol
;;; 形式字面算子，遇到 (lambda ...) 直接 `(apply #'vt-map ...)` 回退，
;;; 于是循环里既没有数组元素类型声明、又是逐元素 funcall，还要为每个
;;; 元素求值一次 (%nan-or-inf-p ...)。实测 1M 元素 69ms，而同类的一元
;;; 逐元素 vt-abs（用 #'abs 走内联）只要 1.7ms —— 差 40 倍；
;;; numpy.floor 是 0.19ms，差 370 倍。
;;;
;;; 改法：把 DIVISOR=1（默认值，也是 numpy 唯一存在的形态）固化成
;;; 单参**命名**函数，交给 vt-fast-map 内联进元素类型循环；DIVISOR≠1
;;; 是本库扩展（numpy 无对应物），仍走原闭包路径，语义逐位不变。
;;; ------------------------------------------------------------------
(defmacro %floor-family-body1 (x op)
  "DIVISOR 恒为 1 时 %floor-family-body 的等价展开（供内联快路径使用）。"
  `(if (and (floatp ,x) (%nan-or-inf-p ,x))
       ,x
       (let ((res (nth-value 0 (,op ,x))))
         (if (floatp ,x)
             (if (and (zerop res) (minusp (float-sign ,x)))
                 (- (float 0.0 ,x))
                 (float res ,x))
             res))))

;;; ------------------------------------------------------------------
;;; FLOOR / CEILING 走浮点取整原语（v0.4.20 性能补漏）
;;;
;;; `%floor-family-body1' 对四个函数一视同仁，但 SBCL 的四个原语**不是**
;;; 一样贵的（1M double-float，纯循环微基准，单位 ns/元素）：
;;;
;;;     (float (nth-value 0 (floor x)))    2.26      (ffloor x)     1.79
;;;     (float (nth-value 0 (ceiling x)))  2.21      (fceiling x)   2.23
;;;     (float (nth-value 0 (round x)))    1.04      (fround x)     6.42
;;;     (float (nth-value 0 (truncate x))) 1.07      (ftruncate x)  2.28
;;;
;;; 所以「统一换成 f 前缀」是错的 —— 表里两列不是逐格都更便宜：
;;; ROUND / TRUNCATE 的整数版有 cvtsd2si 直通（1 ns），浮点版反而慢 6 倍。
;;; 只有 FLOOR / CEILING 这一列该换，因为它们的整数版要走
;;; `%UNARY-TRUNCATE-DOUBLE-FLOAT-TO-BIGNUM' 的分派（编译器无法证明结果
;;; 落在 fixnum 内，于是生成「可能分配 bignum」的那条路），换完之后连
;;; `(float res x)' 那次 integer→float 转换也一并省了。
;;;
;;; 换 FLOOR / CEILING 还顺带修正了负数零：`(ffloor -0.0d0)' 是 `-0.0d0'，
;;; `(fceiling -0.5d0)' 也是 `-0.0d0'，而原写法 `(float 0 x)' 恒给 `+0.0'
;;; —— `(minusp (float-sign -0.0d0))' 是 NIL（`-0.0 = 0'），所以原来那句
;;; 「负零修正」对 `-0.0' 输入根本不触发。numpy 的 `np.floor(-0.0)' /
;;; `np.ceil(-0.0)' 都是 `-0.0'，改后与 numpy 对齐（见 CONVENTIONS §7.4.8）。
;;; ------------------------------------------------------------------
(defmacro %floor-family-body1f (x op)
  "FLOOR/CEILING 的 DIVISOR=1 展开：直接用浮点取整原语。

   OP 是 `ffloor' / `fceiling'。与 `%floor-family-body1' 的结果在**所有
   有限值**上逐位相同（浮点取整不经过整数中转，不存在 bignum 往返），
   NaN/±Inf 仍按原样传播、整数输入仍返回整数。"
  `(if (and (floatp ,x) (%nan-or-inf-p ,x))
       ,x
       (,op ,x)))

(declaim (inline %floor1 %ceiling1 %round1 %truncate1))
(defun %floor1 (x)    (%floor-family-body1f x ffloor))
(defun %ceiling1 (x)  (%floor-family-body1f x fceiling))
(defun %round1 (x)    (%floor-family-body1 x round))
(defun %truncate1 (x) (%floor-family-body1 x truncate))

(defun vt-floor (vt &key (divisor 1) out dtype)
  "逐元素向下取整（可除 DIVISOR）。
      NaN/±Inf 原样传播（对标 numpy.floor）；整数输入保持整数 dtype。
      :out 契约同 vt-+。"
    (when (%cx-reject vt)
    (error "vt-floor: 不支持复数输入（numpy 同样拒绝）。见 CONVENTIONS §16.11"))
(if (eql divisor 1)
      (vt-fast-map #'%floor1 vt :out out :dtype dtype)
      (vt-map (lambda (x) (%floor-family-body x floor))
              vt :out out :dtype dtype)))

(defun vt-ceiling (vt &key (divisor 1) out dtype)
  "逐元素向上取整（可除 DIVISOR）。
      NaN/±Inf 原样传播（对标 numpy.ceil）；整数输入保持整数 dtype。
      :out 契约同 vt-+。"
    (when (%cx-reject vt)
    (error "vt-ceiling: 不支持复数输入（numpy 同样拒绝）。见 CONVENTIONS §16.11"))
(if (eql divisor 1)
      (vt-fast-map #'%ceiling1 vt :out out :dtype dtype)
      (vt-map (lambda (x) (%floor-family-body x ceiling))
              vt :out out :dtype dtype)))

(defun vt-round (vt &key (divisor 1) out dtype)
  "逐元素四舍五入取整（可除 DIVISOR）。
      NaN/±Inf 原样传播（对标 numpy.round）；整数输入保持整数 dtype。
      注意：舍入策略为「最近偶数」，与 CL round 一致。"
  (when (%cx-any-p vt)
    (return-from vt-round (%cx-op-round vt :divisor divisor :out out :dtype dtype)))
  (if (eql divisor 1)
      (vt-fast-map #'%round1 vt :out out :dtype dtype)
      (vt-map (lambda (x) (%floor-family-body x round))
              vt :out out :dtype dtype)))

(defun vt-truncate (vt &key (divisor 1) out dtype)
  "逐元素向零取整（可除 DIVISOR）。
      NaN/±Inf 原样传播（对标 numpy.trunc）；整数输入保持整数 dtype。
      :out 契约同 vt-+。"
    (when (%cx-reject vt)
    (error "vt-truncate: 不支持复数输入（numpy 同样拒绝）。见 CONVENTIONS §16.11"))
(if (eql divisor 1)
      (vt-fast-map #'%truncate1 vt :out out :dtype dtype)
      (vt-map (lambda (x) (%floor-family-body x truncate))
              vt :out out :dtype dtype)))

(defun vt-rint (vt &key out dtype)
  "逐元素取整到最近偶数（对标 numpy.rint）。
      NaN/±Inf 原样传播；整数输入保持整数 dtype。:out 契约同 vt-+。

   性能（v0.4.20 补漏）：本函数此前是取整族里**唯一**还留着匿名 lambda 的
   一个 —— `vt-fast-map` 只对 `(function <符号>)` 内联，`(lambda (x) …)`
   直接 `(apply #'vt-map …)` 回退成逐元素 funcall + 泛型 aref。
   1M float64 实测 29.0 ms（运行间 29~31），而同族 vt-round 只要 2.5 ms。
   算子体与 `%ROUND1` **逐字相同**（rint 的定义就是「最近偶数」，
   与 CL `round` 的舍入策略一致，两者只差一个入口名），
   因此直接复用同一个内联算子，语义逐位不变。"
  (when (%cx-reject vt)
    (error "vt-rint: 不支持复数输入（numpy 同样拒绝）。见 CONVENTIONS §16.11"))
  (vt-fast-map #'%round1 vt :out out :dtype dtype))

#+sbcl (sb-ext::gc :full t) ;; 在编译期间垃圾回收内存，防止爆炸
